"""
ingest.py - CLI ingestion script
Usage:
    python ingest.py --text "your text here" --source "source_name"
    python ingest.py --file path/to/file.txt --source "source_name"
"""
import argparse
import sys
from uuid import uuid4
import chromadb
from rag.ingestion.embedding.providers.hf_simple import HuggingFaceProvider
from rag.ingestion.chunking.rule_based import RuleBasedChunker
from rag.ingestion.models import Document
from rag.config import MasterConfig

def ingest(text: str, source: str = "manual"):
    config = MasterConfig()

    print(f"Chunking text ({len(text)} chars)...")
    doc = Document(id=str(uuid4()), text=text, metadata={"source": source})
    chunker = RuleBasedChunker(max_tokens=512, overlap=50)
    chunks = chunker.chunk(doc)
    print(f"Chunks created: {len(chunks)}")

    print("Loading embedding model...")
    provider = HuggingFaceProvider(model_name=config.embedding_model)
    texts = [c.text for c in chunks]
    embeddings = provider.embed_sync(texts)
    print(f"Embeddings done: {len(embeddings)}")

    client = chromadb.PersistentClient(path=config.chromadb_persist_dir)
    col = client.get_or_create_collection(
        name=config.chromadb_collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [str(c.id) for c in chunks]
    metadatas = [{"source": source, "chunk_index": str(i)} for i in range(len(chunks))]
    col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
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