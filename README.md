# 📄 DocuMind — AI PDF Question Answering System

A RAG (Retrieval-Augmented Generation) system that lets you 
ask questions about your PDF documents using AI.

## 🚀 Features
- Upload any PDF and ask questions about it
- Semantic search using vector embeddings
- Powered by Groq LLaMA 3.3 (free!)
- Cloud vector storage with Supabase pgvector

## 🛠️ Tech Stack
- Python
- LangChain
- HuggingFace Embeddings
- Supabase + pgvector
- Groq + LLaMA 3.3
- PyPDF

## ⚙️ Setup

1. Clone the repo
   git clone https://github.com/yourusername/documind.git

2. Create virtual environment
   python -m venv venv
   venv\Scripts\activate

3. Install dependencies
   pip install -r requirements.txt

4. Create .env file
   GROQ_API_KEY=your_groq_key
   SUPABASE_URL=your_supabase_url
   SUPABASE_KEY=your_supabase_key

5. Add PDFs to pdfs/ folder

6. Run
   python rag_app.py

## 📦 Requirements
See requirements.txt