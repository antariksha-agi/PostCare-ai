"""Builds the searchable knowledge base from the discharge packet.

Run `python ingest.py` once before starting the server (Render does this at build time).
Delete the chroma_db folder to rebuild it after changing the PDF.
"""
import os
import shutil
import urllib.request
from pathlib import Path

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).resolve().parent
PDF_PATH = HERE / "heart_failure_Patient-Discharge-Packet_2022.pdf"
DB_DIR = HERE / "chroma_db"

# Keep the model inside the project, so the copy downloaded at build time is there at run time
ONNXMiniLM_L6_V2.DOWNLOAD_PATH = HERE / "models" / "all-MiniLM-L6-v2"


class SmallEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 through ONNX, so torch isn't needed."""

    def __init__(self):
        self.model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), 8):  # small batches keep memory low
            vectors.extend([float(x) for x in v] for v in self.model(texts[start:start + 8]))
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def get_pdf():
    """Use the local PDF, or fetch it from GUIDE_URL. The PDF is never stored in the repo."""
    if not PDF_PATH.exists():
        url = os.getenv("GUIDE_URL")
        if not url:
            raise FileNotFoundError(f"Add {PDF_PATH.name} to this folder, or set GUIDE_URL")
        request = urllib.request.Request(url, headers={"User-Agent": "PostCare-AI demo"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if not data.startswith(b"%PDF"):
            raise ValueError("GUIDE_URL did not return a PDF")
        PDF_PATH.write_bytes(data)
    return PDF_PATH


def ingest_pipeline():
    embeddings = SmallEmbeddings()
    ready = DB_DIR / "ready"
    if ready.exists():
        return Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)

    shutil.rmtree(DB_DIR, ignore_errors=True)  # a half-built folder from a failed run
    documents = PyPDFLoader(str(get_pdf())).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=str(DB_DIR))
    ready.write_text(f"{len(chunks)} chunks")
    return store


if __name__ == "__main__":
    ingest_pipeline()
    print("Knowledge base ready:", (DB_DIR / "ready").read_text())
