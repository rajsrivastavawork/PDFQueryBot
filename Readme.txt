# 📄 PDF Question Answering System (RAG Project)

A local **Retrieval-Augmented Generation (RAG)** based PDF Question Answering System built using:

- Streamlit
- LangChain
- ChromaDB
- Ollama
- Llama3
- Nomic Embeddings

This application allows users to:

✅ Upload PDF files  
✅ Convert PDF text into embeddings  
✅ Store embeddings in a vector database  
✅ Ask questions from the uploaded PDF  
✅ Retrieve context-aware answers using LLMs  

---

# 🚀 Features

- Local LLM execution using Ollama
- PDF text extraction
- Intelligent chunking
- Vector similarity search
- Context-aware answers
- Source chunk display
- Chat history
- Persistent Chroma vector database

---

# 📁 Project Structure

```bash
StudentEasyAnswer/
│
├── pdfenv/                  # Python virtual environment
│
├── vectorstore/             # ChromaDB persistent vector database
│
├── pdf_rag_chatbot_app.py   # Main Streamlit application
│
└── README.md                # Project documentation

---

# 🚀 Application Workflow


PDF Upload
    ↓
PDF Loader
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
Chroma Vector Store
    ↓
Similarity Retrieval
    ↓
Llama3 Response Generation
    ↓
Answer Display