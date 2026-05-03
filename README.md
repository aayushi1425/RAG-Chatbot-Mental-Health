# Mental Health Support RAG Chatbot 🧠💬

A specialized Mental Health Support Assistant built with LangChain, ChromaDB, and Chainlit. This project uses Retrieval-Augmented Generation (RAG) to provide empathetic, context-aware responses backed by a custom knowledge base of mental health encyclopedias and therapy conversational datasets.

## Features ✨

- **Retrieval-Augmented Generation (RAG):** Context-aware responses based on a custom knowledge base (PDFs and Text files).
- **Empathy & Therapy Context:** Specifically designed to converse naturally like a supportive therapist or friend.
- **Crisis Guardrails:** Intercepts sensitive keywords and immediately provides emergency contact information.
- **Lightning Fast Inference:** Integrated with Groq's API for incredibly fast LLM responses using the `llama-3.3-70b-versatile` model.
- **Beautiful UI:** Powered by Chainlit for a modern, responsive, and streaming chat interface.

## Project Structure 📂

```text
RAG-Chatbot/
├── app.py                         # Main Chainlit application & LangChain pipeline
├── data/                          # Directory for custom text/PDF knowledge files
├── utils/
│   ├── ingest_massive_data.py     # Script to embed HuggingFace datasets into ChromaDB
│   └── rag_pipeline.py            # Logic for reading local files and building vector store
├── requirements.txt               # Python dependencies
├── .env                           # Environment variables (API Keys) - DO NOT COMMIT
└── .gitignore                     # Git ignore rules
```
*(Note: `vectorstore/` and `venv/` will be generated locally and are purposefully ignored by git).*

## Installation 🛠️

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd RAG-Chatbot
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the root directory and add your Groq API Key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
   *You can get a free key from the [Groq Console](https://console.groq.com/keys).*

## Usage 🚀

### 1. Populate the Knowledge Base
You have two options to build the vector database (`vectorstore/`):

- **Option A (Local Files):** Drop your own `.txt` or `.pdf` files into the `data/` directory. The application will automatically embed them the first time you run it.
- **Option B (Massive Datasets):** Run the ingestion script to pull rich mental health counseling datasets directly from HuggingFace:
  ```bash
  python utils/ingest_massive_data.py
  ```

### 2. Start the Chatbot
Run the application using Chainlit:
```bash
chainlit run app.py -w
```

### 3. Chat
Navigate to [http://localhost:8000](http://localhost:8000) in your web browser to start interacting with the assistant!

## Disclaimer ⚠️

This application is designed as an educational tool and prototype. While it provides supportive responses based on psychological contexts, it **does not provide medical diagnoses** and is **not a substitute for professional medical advice or therapy**. In case of emergency, please reach out to emergency services or suicide lifelines immediately.
