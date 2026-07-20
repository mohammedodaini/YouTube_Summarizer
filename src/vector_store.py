import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_milvus import Milvus

MILVUS_URI = "./milvus_demo.db" # Milvus Lite local file
COLLECTION_NAME = "youtube_transcripts"

def get_embeddings():
    """Returns the Gemini embeddings model."""
    if not os.environ.get("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is not set")
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def chunk_text(text: str) -> list[Document]:
    """Splits the transcript text into manageable chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_text(text)
    # Convert chunks to Document objects
    documents = [Document(page_content=chunk) for chunk in chunks]
    return documents

def store_in_milvus(documents: list[Document]):
    """Stores the documents in Milvus vector database."""
    embeddings = get_embeddings()
    
    # Store documents in Milvus Lite
    vector_db = Milvus.from_documents(
        documents,
        embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": MILVUS_URI},
        drop_old=True, # Drop existing data for this simple demo
    )
    return vector_db

def get_vector_store():
    """Returns the Milvus vector store instance for retrieval."""
    embeddings = get_embeddings()
    return Milvus(
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": MILVUS_URI},
    )
