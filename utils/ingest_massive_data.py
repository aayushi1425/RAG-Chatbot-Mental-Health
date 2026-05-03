import os
from datasets import load_dataset
from langchain_huggingface import HuggingFaceEmbeddings
# Use newer langchain-chroma
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def ingest_datasets():
    print("Loading HuggingFace Datasets...")
    docs = []
    
    # 1. Educational / FAQ Dataset
    try:
        print("Loading Educational Dataset (heliosbrahma/mental_health_chatbot_dataset)...")
        dataset1 = load_dataset("heliosbrahma/mental_health_chatbot_dataset", split="train")
        # Taking 250 high-quality rows so the local database builds reasonably fast
        for row in dataset1.select(range(min(250, len(dataset1)))):
            # This dataset usually contains a 'text' column with the conversation
            docs.append(Document(page_content=row['text'], metadata={"source": "heliosbrahma_educational"}))
    except Exception as e:
        print(f"Error loading educational dataset: {e}")

    # 2. Conversational Therapy Examples
    try:
        print("Loading Conversational Dataset (Amod/mental_health_counseling_conversations)...")
        dataset2 = load_dataset("Amod/mental_health_counseling_conversations", split="train")
        # Taking 250 high-quality therapy responses
        for row in dataset2.select(range(min(250, len(dataset2)))):
            text = f"Patient asks: {row['Context']}\nTherapist replies: {row['Response']}"
            docs.append(Document(page_content=text, metadata={"source": "amod_counseling"}))
    except Exception as e:
        print(f"Error loading conversational dataset: {e}")

    print(f"Total encyclopedia documents loaded: {len(docs)}")
    if not docs:
        print("No documents were loaded. Exiting.")
        return
        
    print("Initializing Embeddings (this may take a moment)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    print("Connecting to ChromaDB...")
    vectorstore = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings
    )
    
    print("Adding documents to ChromaDB in batches...")
    batch_size = 50
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i+batch_size]
        print(f"Adding batch {i//batch_size + 1}/{(len(docs)-1)//batch_size + 1}...")
        vectorstore.add_documents(batch)
        
    print("✅ Massive Data Ingestion complete! The database is now much smarter.")

if __name__ == "__main__":
    ingest_datasets()
