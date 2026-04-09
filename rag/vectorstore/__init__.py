"""
rag/vectorstore/

Public API of the vector store module. External code imports from here.
Internal code imports directly from submodules.

Exposed surface:
  - VectorStore        : the abstract interface
  - VectorStoreWriter  : the bridge that plugs into IngestionPipeline
  - build              : factory to create a VectorStore from config
  - Config classes     : for wiring
  - Model classes      : for consuming results
"""

from .base import VectorStore
from .config import ChromaDBConfig, PineconeConfig, VectorStoreConfig
from .errors import (
    VectorStoreConfigError,
    VectorStoreConnectionError,
    VectorStoreDeleteError,
    VectorStoreError,
    VectorStoreHealthCheckError,
    VectorStoreReadError,
    VectorStoreWriteError,
)
from .models import SearchResult, VectorRecord, VectorStoreStats, WriteResult
from .registry import build
from .writer import VectorStoreWriter

__all__ = [
    # Core
    "VectorStore",
    "VectorStoreWriter",
    "build",
    # Config
    "VectorStoreConfig",
    "ChromaDBConfig",
    "PineconeConfig",
    # Models
    "VectorRecord",
    "SearchResult",
    "WriteResult",
    "VectorStoreStats",
    # Errors
    "VectorStoreError",
    "VectorStoreConnectionError",
    "VectorStoreWriteError",
    "VectorStoreReadError",
    "VectorStoreDeleteError",
    "VectorStoreConfigError",
    "VectorStoreHealthCheckError",
]