import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Configuration constants
DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def build_vector_store():
    """
    Loads documents, splits them, and stores them in ChromaDB.
    Runs only if vectorstore is empty or missing.
    """
    print("Loading documents from data directory...")
    # Using a simple TextLoader for all .txt files to keep MVP simple
    # DirectoryLoader can also be used if multiple types are present.
    text_loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    pdf_loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    
    docs = []
    try:
        docs.extend(text_loader.load())
    except Exception as e:
        print(f"Error loading text files: {e}")
        
    try:
        docs.extend(pdf_loader.load())
    except Exception as e:
        print(f"Error loading pdf files: {e}")

    if not docs:
        print("No documents found in 'data/' directory. Make sure you have text or PDF files there.")
        return None

    print(f"Loaded {len(docs)} documents. Splitting into chunks...")
    
    # Step 2: Text Splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    splits = text_splitter.split_documents(docs)
    
    print(f"Created {len(splits)} chunks. Generating embeddings...")
    
    # Step 3: Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # Step 4: Vector Database via ChromaDB
    print("Saving into Chroma vectorstore...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=VECTORSTORE_DIR
    )
    # Persisting the database explicitly is not needed in the newer versions, it's auto-saved 
    # but defining persist_directory at creation handles it.
    
    return vectorstore

def get_retriever():
    """
    Returns the vectorstore retriever setup with k=3
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # Check if vectorstore exists, if not build it
    if not os.path.exists(VECTORSTORE_DIR) or not os.listdir(VECTORSTORE_DIR):
        print("Vectorstore not found. Building a new one...")
        vectorstore = build_vector_store()
    else:
        print("Loading existing vectorstore...")
        vectorstore = Chroma(persist_directory=VECTORSTORE_DIR, embedding_function=embeddings)
        
    if vectorstore is None:
        return None
        
    # Step 5: RAG Retrieval
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return retriever

if __name__ == "__main__":
    # If run directly, just test the build
    get_retriever()
