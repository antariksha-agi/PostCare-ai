from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class SmallEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 through ONNX, so torch isn't needed."""

    def __init__(self):
        self.model = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return [[float(x) for x in vector] for vector in self.model(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def ingest_pipeline():
    loader = PyPDFLoader("heart_failure_Patient-Discharge-Packet_2022.pdf")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = text_splitter.split_documents(documents)

    return Chroma.from_documents(documents=text_chunks, embedding=SmallEmbeddings())
