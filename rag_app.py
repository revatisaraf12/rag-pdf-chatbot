import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from supabase import create_client
import json

# ── 1. Load environment variables ────────────────────────────
load_dotenv()
groq_key     = os.getenv("GROQ_API_KEY")
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

# ── 2. Connect to Supabase ───────────────────────────────────
print("🔗 Connecting to Supabase...")
supabase_client = create_client(supabase_url, supabase_key)
print("   Connected ✅")

# ── 3. Load PDFs ─────────────────────────────────────────────
print("📄 Loading PDFs...")
loader = PyPDFDirectoryLoader("pdfs/")
documents = loader.load()
print(f"   Loaded {len(documents)} pages")

# ── 4. Split into chunks ─────────────────────────────────────
print("✂️  Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"   Created {len(chunks)} chunks")

# ── 5. Load Embeddings model ─────────────────────────────────
print("🔢 Loading embeddings model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("   Embeddings model loaded ✅")

# ── 6. Upload chunks to Supabase ─────────────────────────────
print("☁️  Uploading to Supabase...")
for i, chunk in enumerate(chunks):
    embedding_vector = embeddings.embed_query(chunk.page_content)
    supabase_client.table("documents").insert({
        "content": chunk.page_content,
        "metadata": json.dumps(chunk.metadata),
        "embedding": embedding_vector
    }).execute()
    print(f"   Uploaded chunk {i+1}/{len(chunks)}")
print("   All chunks uploaded ✅")

# ── 7. Setup Groq LLM ────────────────────────────────────────
print("🤖 Loading Groq LLM...")
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_key,
    temperature=0
)
print("   Groq LLM ready ✅")

# ── 8. Search function ───────────────────────────────────────
def search_documents(query: str, k: int = 3):
    query_embedding = embeddings.embed_query(query)
    result = supabase_client.rpc(
        "match_documents",
        {
            "query_embedding": query_embedding,
            "match_count": k
        }
    ).execute()
    return "\n\n".join([row["content"] for row in result.data])

# ── 9. Build RAG chain ───────────────────────────────────────
print("🔗 Building RAG chain...")
prompt = PromptTemplate.from_template("""
You are a helpful assistant. Use the context below to answer the question.
If the answer is not in the context, just say "I don't know".

Context:
{context}

Question:
{question}

Answer:
""")

rag_chain = (
    {"context": lambda q: search_documents(q), "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print("   RAG chain ready ✅")

# ── 10. Ask questions in a loop ──────────────────────────────
print("\n✅ RAG system ready! Type 'exit' to quit.\n")

while True:
    question = input("❓ Your question: ").strip()
    if question.lower() == "exit":
        print("👋 Goodbye!")
        break
    if not question:
        continue

    print("\n🔍 Searching your documents...\n")
    answer = rag_chain.invoke(question)
    print(f"💬 Answer:\n{answer}")
    print("-" * 50 + "\n")