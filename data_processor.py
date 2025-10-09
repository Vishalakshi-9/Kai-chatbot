import json
import os
from typing import List, Dict
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.documents import Document

DATA_FILE = "kiit_scraped.json"
FAISS_INDEX_PATH = "faiss_index.bin"

def load_and_chunk_data(data: List[Dict]) -> List[Document]:
    documents = []
    for item in data:
        content = (
            f"URL: {item.get('url', 'N/A')}\n"
            f"Title: {item.get('title', 'N/A')}\n"
            f"Description: {item.get('meta_description', 'N/A')}\n"
            f"Headings H1: {', '.join(item['headings'].get('h1', []))}\n"
            f"Headings H2: {', '.join(item['headings'].get('h2', []))}\n"
            f"Phone Numbers: {', '.join(item.get('phones', []))}\n"
            f"PDF Links: {', '.join(item.get('pdf_links', []))}"
        )
        doc = Document(
            page_content=content,
            metadata={"source": item.get('url', 'Unknown'), "title": item.get('title', 'Unknown')}
        )
        documents.append(doc)
    print(f"Loaded {len(documents)} documents from {DATA_FILE}")
    return documents

def create_vector_store(documents: List[Document]):
    print("Initializing embedding model (sentence-transformers/all-MiniLM-L6-v2)...")
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    print("Creating FAISS index...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"✅ FAISS index saved successfully to {FAISS_INDEX_PATH}")

if __name__ == "__main__":
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found.")
    else:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        docs = load_and_chunk_data(raw_data)
        if docs:
            create_vector_store(docs)
