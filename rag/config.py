"""
rag/config.py

Master configuration for the entire RAG system.
NOW USING FREE SERVICES (Groq + sentence-transformers).
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class MasterConfig:
    """Master configuration - ALL FREE."""
    
    # API Keys
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")  # FREE - get from console.groq.com
    
    # Embedding (LOCAL - no API key needed)
    embedding_provider: str = "sentence_transformer"
    embedding_model: str = "all-MiniLM-L6-v2"  # ~80MB download, 384-dim
    embedding_batch_size: int = 128
    
    # Vector Store (LOCAL - no API key needed)
    vector_store_provider: str = "chromadb"
    chromadb_persist_dir: str = "./chroma_db"
    chromadb_collection_name: str = "rag_documents"
    
    # Generation (FREE API)
    generation_provider: str = "groq"  # Changed from "openai"
    generation_model: str = "llama-3.1-8b-instant"  # Free Groq model
    generation_temperature: float = 0.1
    generation_max_tokens: int = 1000
    
    # Retrieval
    retrieval_top_k: int = 20
    reranker_top_k: int = 5
    
    # Improvement
    evaluation_sampling_rate: float = 0.15
    min_evals_for_update: int = 100
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    def validate(self):  # ← ADD THIS METHOD
        """Validate required configuration."""
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is required. Get a free key from https://console.groq.com"
            )