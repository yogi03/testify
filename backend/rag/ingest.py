from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.vectorstore import get_vector_collection
from rag.embeddings import get_embeddings

def ingest_pdf(file_path: str, doc_id: str, user_id: str):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    return process_and_store(docs, doc_id, user_id)

def ingest_url(url: str, doc_id: str, user_id: str):
    loader = WebBaseLoader(url)
    docs = loader.load()
    title = docs[0].metadata.get("title", url) if docs else url
    chunks = process_and_store(docs, doc_id, user_id)
    return title, chunks

def process_and_store(docs, doc_id: str, user_id: str):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    collection = get_vector_collection("testify_docs")
    embeddings_model = get_embeddings()
    
    texts = [doc.page_content for doc in splits]
    metadatas = [{"doc_id": doc_id, "user_id": user_id, "source": doc.metadata.get("source", "unknown")} for doc in splits]
    ids = [f"{doc_id}_{i}" for i in range(len(splits))]
    
    embeddings = embeddings_model.embed_documents(texts)
    
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    return len(splits)
