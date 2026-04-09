"""
rag/vectorstore/config.py

All configuration for vector store providers lives here.
Zero hardcoded values anywhere else in the module.

Design rules:
  - Each provider gets its own config dataclass.
  - A top-level VectorStoreConfig acts as the single entry point.
  - Defaults are set only where they are genuinely safe defaults
    (e.g. batch_size=100). Anything environment-specific (API keys,
    URLs) has NO default — it will fail loudly at startup, not at
    runtime.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ChromaDBConfig:
    """
    Config for the ChromaDB provider.

    persist_directory: where ChromaDB writes its data on disk.
        Set to None for an ephemeral in-memory store (useful in tests).
    collection_name: the name of the ChromaDB collection to use.
    """

    collection_name: str
    persist_directory: Optional[str] = None   # None = in-memory. Set a path for durability.


@dataclass(frozen=True)
class PineconeConfig:
    """
    Config for the Pinecone provider.

    api_key: your Pinecone API key. NEVER hardcode this. Load from env.
    index_name: the Pinecone index to target.
    environment: Pinecone environment string (e.g. "us-east-1").
        Required for Pinecone Starter plans. Set to None for serverless.
    """

    api_key: str                              # Load via os.getenv() at the call site.
    index_name: str
    environment: Optional[str] = None         # None = serverless mode.


@dataclass(frozen=True)
class VectorStoreConfig:
    """
    Top-level config object. The rest of the system only ever sees this.
    Provider-specific configs are nested inside.

    provider: which backend to use. Must match a key in the registry.
    batch_size: how many vectors to upsert in a single call to the provider.
        Tuned per-provider. 100 is safe for both ChromaDB and Pinecone.
    chromadb: populated only when provider == "chromadb".
    pinecone: populated only when provider == "pinecone".
    """

    provider: str                             # "chromadb" | "pinecone"
    batch_size: int = 100
    chromadb: Optional[ChromaDBConfig] = None
    pinecone: Optional[PineconeConfig] = None