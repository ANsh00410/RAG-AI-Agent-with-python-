# 📄 RAG AI Agent for PDF Search

A production-style **Retrieval-Augmented Generation (RAG)** application that lets you upload PDF documents, semantically index their content, and ask natural-language questions — all orchestrated through durable, observable AI workflows.

---

## 🧠 What Is RAG?

Large Language Models (LLMs) are powerful but don't know about *your* private documents. **RAG** solves this by:

1. **Retrieving** the most relevant chunks of text from your documents using vector similarity search
2. **Augmenting** the LLM prompt with those chunks as context
3. **Generating** a grounded answer using only the provided context

This means the LLM doesn't hallucinate — it answers based on your actual PDFs.

---

## 🏗️ Architecture

```
┌─────────────────┐       ┌──────────────────────┐       ┌─────────────────────┐
│   Streamlit UI  │──────▶│   Inngest Dev Server  │──────▶│   FastAPI Worker     │
│  (Frontend)     │ event │  (Workflow Orchestrator)│ HTTP │  (Backend API)       │
│  Port 8501      │       │  Port 8288             │      │  Port 8000           │
└─────────────────┘       └──────────────────────┘       └──────┬──────────────┘
                                                                 │
                          ┌──────────────────────────────────────┤
                          │                                      │
                          ▼                                      ▼
                   ┌─────────────┐                      ┌──────────────┐
                   │  PDF Reader  │                      │  Qdrant DB   │
                   │ (LlamaIndex) │                      │ (Vectors)    │
                   │              │                      │ Port 6333    │
                   └──────┬──────┘                      └──────────────┘
                          │                                      ▲
                          ▼                                      │
                   ┌──────────────┐                              │
                   │  Sentence    │     384-dim vectors          │
                   │  Splitter    │─────────────────────────────▶│
                   │  + Embedder  │
                   └──────────────┘
                          
                   ┌──────────────┐
                   │   Groq API   │
                   │ (Llama 3.1)  │◀─── context + question
                   │              │───▶ generated answer
                   └──────────────┘
```

---

## 🔄 How It Works — Step by Step

### Phase 1: PDF Ingestion (`rag/ingest-pdf` event)

```
User uploads PDF ──▶ Streamlit saves file ──▶ Fires Inngest event
                                                      │
                                                      ▼
                                              ┌───────────────┐
                                              │  Step 1:      │
                                              │  load-and-    │
                                              │  chunk        │
                                              └───────┬───────┘
                                                      │
                                           PDFReader extracts text
                                           SentenceSplitter chunks it
                                           (1000 chars, 200 overlap)
                                                      │
                                                      ▼
                                              ┌───────────────┐
                                              │  Step 2:      │
                                              │  embed-and-   │
                                              │  upsert       │
                                              └───────┬───────┘
                                                      │
                                           BGE-small-en embeds chunks
                                           into 384-dim vectors
                                                      │
                                           Vectors + text stored
                                           in Qdrant collection
```

**What happens at each step:**

1. **PDF Reading** — `LlamaIndex PDFReader` extracts raw text from each page of the uploaded PDF
2. **Chunking** — `SentenceSplitter` breaks the text into overlapping chunks of ~1000 characters with 200-character overlap (so no context is lost at boundaries)
3. **Embedding** — `SentenceTransformer` (BAAI/bge-small-en-v1.5) converts each text chunk into a 384-dimensional vector that captures its semantic meaning
4. **Storage** — Each vector + its source text is stored in Qdrant as a point with metadata (source file name, original text)

### Phase 2: Question Answering (`rag/query_pdf_ai` event)

```
User asks question ──▶ Fires Inngest event
                              │
                              ▼
                      ┌───────────────┐
                      │  Step 1:      │
                      │  embed-and-   │
                      │  search       │
                      └───────┬───────┘
                              │
                   Question is embedded into
                   a 384-dim vector, then
                   Qdrant finds top-K most
                   similar chunks (cosine)
                              │
                              ▼
                      ┌───────────────┐
                      │  Step 2:      │
                      │  llm-answer   │
                      └───────┬───────┘
                              │
                   Retrieved chunks are sent
                   as context to Groq's
                   Llama 3.1 8B model
                              │
                              ▼
                      Answer + Sources
                      returned to UI
```

**What happens at each step:**

1. **Query Embedding** — The user's question is embedded into the same 384-dim vector space
2. **Vector Search** — Qdrant finds the top-K most similar chunks using cosine similarity
3. **LLM Generation** — The retrieved chunks are injected into a prompt and sent to Llama 3.1 8B (via Groq) which generates a grounded answer
4. **Response** — The answer and source file names are returned to the Streamlit UI

---

## 🛠️ Tech Stack — What & Why

### FastAPI (`main.py`)
The **backend API server**. It hosts the Inngest webhook endpoint (`/api/inngest`) that receives events and executes workflow functions. FastAPI was chosen for its async support and automatic OpenAPI docs.

### Inngest (`inngest` library)
The **workflow orchestrator**. Instead of running PDF processing as a fragile synchronous call, Inngest:
- Breaks work into **durable steps** — if a step fails, only that step retries (not the whole pipeline)
- Provides **observability** — you can see every step's input/output in the Inngest dashboard
- Enables **flow control** — throttling, rate limiting, concurrency limits, debounce, and batching

### Qdrant (`qdrant-client` + Docker)
The **vector database**. Stores document embeddings and performs fast approximate nearest-neighbor search. Each "point" in Qdrant contains:
- A 384-dimensional vector (the semantic embedding)
- A payload with the original text chunk and source filename

### SentenceTransformers (`BAAI/bge-small-en-v1.5`)
The **embedding model**. Runs 100% locally (no API key needed). Converts text into dense vectors where semantically similar texts have vectors close together in cosine distance.

| Property | Value |
|---|---|
| Model | BAAI/bge-small-en-v1.5 |
| Dimensions | 384 |
| Speed | ~100 chunks/sec on CPU |
| Quality | Top-tier for its size |

### LlamaIndex (`llama-index-readers-file`, `llama-index-core`)
Used for **PDF parsing** (`PDFReader`) and **text chunking** (`SentenceSplitter`). LlamaIndex handles edge cases in PDF extraction (multi-column layouts, headers/footers, etc.).

### Groq API (`Llama 3.1 8B Instant`)
The **LLM provider**. Groq runs Llama 3.1 on custom LPU hardware for extremely fast inference (~500 tokens/sec). The model generates answers using only the retrieved context — no hallucination.

### Streamlit (`streamlit_app.py`)
The **frontend UI**. Provides:
- A file uploader for PDFs
- A question input form
- Real-time polling for answers from Inngest workflow runs

---

## ⚙️ Flow Controls

The ingest function uses Inngest's built-in flow controls to protect the system:

```python
@inngest_client.create_function(
    fn_id="RAG : Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest-pdf"),
    throttle=inngest.Throttle(limit=2, period=timedelta(minutes=1)),
    rate_limit=inngest.RateLimit(limit=1, period=timedelta(hours=4), key="event.data.source_id")
)
```

| Control | What It Does | Excess Events |
|---|---|---|
| **Throttle** | Max 2 ingestions per minute globally | Queued (run later) |
| **Rate Limit** | Same PDF only once every 4 hours | Dropped (skipped) |

---

## 📁 Project Structure

```
├── main.py             # FastAPI app + Inngest workflow functions
│                       #   - rag_ingest_pdf: load → chunk → embed → store
│                       #   - rag_query_pdf_ai: embed query → search → LLM answer
│
├── streamlit_app.py    # Streamlit frontend (upload PDFs, ask questions)
│
├── data_loader.py      # PDF reading (LlamaIndex), chunking (SentenceSplitter),
│                       #   and embedding (SentenceTransformers)
│
├── vector_db.py        # Qdrant client wrapper (upsert, search, collection mgmt)
│
├── custom_types.py     # Pydantic models for type-safe step I/O between
│                       #   Inngest workflow steps
│
├── pyproject.toml      # Project metadata and dependencies (managed by uv)
├── uv.lock             # Locked dependency versions
├── .python-version     # Python 3.12+
├── .env                # API keys (GROQ_API_KEY) — NOT committed
└── .gitignore          # Excludes .env, .venv, uploads, qdrant_storage
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.12+**
- [**uv**](https://docs.astral.sh/uv/) — Python package manager
- [**Docker**](https://www.docker.com/) — for running Qdrant
- [**Node.js / npx**](https://nodejs.org/) — for Inngest CLI
- A [**Groq API key**](https://console.groq.com/) — free tier available

### 1. Clone & Install

```bash
git clone https://github.com/ANsh00410/RAG-AI-Agent-with-python-.git
cd RAG-AI-Agent-with-python-
uv sync
```

### 2. Configure Environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Start Qdrant (Docker)

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

### 4. Start All Services (3 terminals)

**Terminal 1 — Inngest Dev Server:**
```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

**Terminal 2 — FastAPI Worker:**
```bash
uv run uvicorn main:app
```

**Terminal 3 — Streamlit UI:**
```bash
uv run streamlit run streamlit_app.py
```

### 5. Use the App

1. Open `http://localhost:8501` in your browser
2. **Upload a PDF** — it gets chunked, embedded, and stored in Qdrant
3. **Ask a question** — the app retrieves relevant chunks and generates an answer
4. View workflow runs at `http://localhost:8288` (Inngest dashboard)

---

## 🔑 Key Concepts

| Concept | Explanation |
|---|---|
| **Embedding** | Converting text into a numerical vector that captures its meaning |
| **Vector Search** | Finding the most similar vectors (= most relevant text) to a query |
| **Cosine Similarity** | A measure of how similar two vectors are (1.0 = identical, 0.0 = unrelated) |
| **Chunking** | Breaking large documents into smaller overlapping pieces for better retrieval |
| **Durable Steps** | Each step in a workflow is retried independently on failure |
| **Throttling** | Limiting how many functions can run in a time window |
| **Rate Limiting** | Preventing the same event from triggering too frequently |

---

## 📝 License

MIT
