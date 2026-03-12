import chromadb
from chromadb.config import Settings
import os

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "../chroma_db")

# Initialize ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

def get_vector_collection(collection_name: str):
    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
