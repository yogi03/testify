from rag.vectorstore import chroma_client
from rag.embeddings import get_embeddings
from langchain_chroma import Chroma

def get_retriever(k: int = 10, doc_id: str = None):
    embeddings_model = get_embeddings()
    vectorstore = Chroma(
        client=chroma_client,
        collection_name="testify_docs",
        embedding_function=embeddings_model,
    )
    
    search_kwargs = {"k": k}
    if doc_id:
        search_kwargs["filter"] = {"doc_id": doc_id}
        
    return vectorstore.as_retriever(search_kwargs=search_kwargs)
