import os
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.documents import Document

FAISS_INDEX_PATH = "faiss_index.bin"
app = FastAPI(title="KAI - KIIT Assistant (Offline)", version="1.0.0")

vector_store = None
embeddings = None

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query_received: str
    response: str
    source_documents: List[Dict[str, Any]] = []

@app.on_event("startup")
def load_rag_components():
    global vector_store, embeddings
    print("🚀 Starting KAI backend...")
    if not os.path.exists(FAISS_INDEX_PATH):
        print(f"❌ FAISS index not found. Run data_processor.py first.")
        return
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    print("✅ FAISS index loaded successfully.")

def generate_offline_answer(query: str, docs: List[Document]) -> str:
    if not docs:
        return "Sorry, no information found in KIIT knowledge base."
    combined_text = "\n\n".join([doc.page_content[:400] for doc in docs])
    return f"Here’s what I found:\n\n{combined_text}"

@app.get("/")
async def root():
    status = "RAG system ready ✅" if vector_store else "RAG system NOT ready ⚠️"
    return {"message": "KAI API is active.", "status": status}

@app.post("/query/", response_model=QueryResponse)
async def handle_chatbot_query(request: QueryRequest):
    if not vector_store:
        raise HTTPException(status_code=503, detail="RAG not loaded. Run data_processor.py first.")
    query = request.query
    retrieved_docs = vector_store.similarity_search(query, k=3)
    source_docs_metadata = [
        {
            "title": doc.metadata.get("title", "N/A"),
            "source": doc.metadata.get("source", "N/A"),
            "content_snippet": doc.page_content[:200] + "..."
        } for doc in retrieved_docs
    ]
    answer = generate_offline_answer(query, retrieved_docs)
    return QueryResponse(query_received=query, response=answer, source_documents=source_docs_metadata)
