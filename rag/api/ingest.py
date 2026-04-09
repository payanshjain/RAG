import argparse
import sys
from uuid import uuid4
import chromadb
from rag.ingestion.embedding.providers.hf_simple import HuggingFaceProvider
from rag.ingestion.chunking.rule_based import RuleBasedChunker
from rag.ingestion.models import Document

def chunk_text(text: str, max_tokens: int = 512, overlap: int = 50):
    doc = Document(id=str(uuid4()), text=text, metadata={})
    chunker = RuleBasedChunker(max_tokens=max_tokens, overlap=overlap)
    return chunker.chunk(doc)

def ingest(text: str, source: str = "manual"):
    print(f"Chunking text ({len(text)} chars)...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")

    print("Loading embedding model...")
    provider = HuggingFaceProvider(model_name="all-MiniLM-L6-v2")
    
    texts = [c.text for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = provider.embed_sync(texts)
    print(f"Embeddings done: dim={len(embeddings[0])}")

    client = chromadb.PersistentClient(path="./chroma_db")
    col = client.get_or_create_collection("rag_documents")
    
    ids = [str(uuid4()) for _ in chunks]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    
    col.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    print(f"Stored {len(chunks)} chunks | Total in DB: {col.count()}")
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest text into RAG system")
    parser.add_argument("--text", type=str, help="Direct text to ingest")
    parser.add_argument("--file", type=str, help="Path to text file")
    parser.add_argument("--source", type=str, default="manual", help="Source label")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        print("Error: provide --text or --file")
        sys.exit(1)

    ingest(text, source=args.source)