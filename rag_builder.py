import os
import json
import pickle
import fitz  # pymupdf
import voyageai
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()

PDFS_DIR = "data/pdfs"
INDEX_DIR = "data/index"

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text.strip()

def chunk_text(text, filename, chunk_size=512, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append({
                "text": chunk,
                "source": filename,
                "chunk_id": len(chunks)
            })
    return chunks

def build_index():
    print("Starting RAG index build...")
    
    all_chunks = []
    pdf_files = [f for f in os.listdir(PDFS_DIR) if f.endswith(".pdf")]
    
    print(f"Found {len(pdf_files)} PDF files")
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(PDFS_DIR, pdf_file)
        print(f"Processing: {pdf_file}")
        
        text = extract_text_from_pdf(pdf_path)
        
        if len(text) < 50:
            print(f"  Skipping {pdf_file} - too little text extracted")
            continue
            
        chunks = chunk_text(text, pdf_file)
        all_chunks.extend(chunks)
        print(f"  Created {len(chunks)} chunks")
    
    print(f"\nTotal chunks created: {len(all_chunks)}")
    
    print("Building BM25 index...")
    tokenized_chunks = [chunk["text"].split() for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    
    print("Creating VoyageAI embeddings...")
    voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
    
    texts = [chunk["text"] for chunk in all_chunks]
    
    embeddings = []
    batch_size = 128
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f"  Embedding batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
        result = voyage_client.embed(batch, model="voyage-large-2")
        embeddings.extend(result.embeddings)
    
    print("Saving index to disk...")
    os.makedirs(INDEX_DIR, exist_ok=True)
    
    with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    
    with open(os.path.join(INDEX_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)
    
    with open(os.path.join(INDEX_DIR, "embeddings.pkl"), "wb") as f:
        pickle.dump(embeddings, f)
    
    print(f"\nIndex built successfully!")
    print(f"Total chunks: {len(all_chunks)}")

if __name__ == "__main__":
    build_index()