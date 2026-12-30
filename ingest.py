"""Builds the searchable knowledge base from guide.md.

Run `python ingest.py` once before starting the server (Render does this at build time).
It rebuilds by itself when guide.md changes.
"""
import hashlib
import shutil
from pathlib import Path

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

HERE = Path(__file__).resolve().parent
GUIDE = HERE / "guide.md"
DB_DIR = HERE / "chroma_db"

# Keep the model inside the project, so the copy downloaded at build time is there at run time
ONNXMiniLM_L6_V2.DOWNLOAD_PATH = HERE / "models" / "all-MiniLM-L6-v2"


class SmallEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 through ONNX, so torch isn't needed."""

    def __init__(self):
        self.model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), 4):  # small batches keep memory low
            vectors.extend([float(x) for x in v] for v in self.model(texts[start:start + 4]))
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def load_sections(text):
    """One chunk per '## ' section, so a rule is never cut in half. Sources aren't searched."""
    sections = [part.strip() for part in text.split("\n## ")[1:]]
    return [section for section in sections if not section.startswith("Sources")]


def ingest_pipeline():
    text = GUIDE.read_text(encoding="utf-8")
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()
    ready = DB_DIR / "ready"
    embeddings = SmallEmbeddings()
    if ready.exists() and ready.read_text() == version:
        return Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)

    shutil.rmtree(DB_DIR, ignore_errors=True)
    store = Chroma.from_texts(load_sections(text), embedding=embeddings, persist_directory=str(DB_DIR))
    ready.write_text(version)
    return store


if __name__ == "__main__":
    ingest_pipeline()
    print("Knowledge base ready:", len(load_sections(GUIDE.read_text(encoding="utf-8"))), "sections")
