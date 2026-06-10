import os
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ─── Embedding model (local, no API key needed) ──────────────────
# BAAI/bge-small-en-v1.5 is fast & high-quality (384-dim vectors)
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

_embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# ─── Groq client (OpenAI-compatible) for LLM calls ───────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str) -> list[str]:
    """Load a PDF file and split it into text chunks."""
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of text chunks using the local HuggingFace model."""
    embeddings = _embed_model.encode(texts, show_progress_bar=True)
    return embeddings.tolist()