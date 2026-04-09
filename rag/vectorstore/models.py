"""
rag/vectorstore/models.py

Pure data contracts for the vector store layer.
These are the ONLY types that cross module boundaries outward.
Nothing in this file imports from any provider — it is provider-agnostic.

Design rule: frozen dataclasses only. These objects are created once,
passed around, and never mutated.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID


@dataclass(frozen=True)
class VectorRecord:
    """
    A single vector record ready to be written to the store.
    This is the internal canonical form — providers translate TO this, not FROM it.
    """

    id: str                          # String form of chunk UUID. Pinecone/ChromaDB both require str IDs.
    vector: List[float]              # The dense embedding.
    metadata: Dict[str, Any]         # Flat key-value payload. Must be serializable to JSON.
    text: str                        # The original chunk text. Stored alongside for retrieval.


@dataclass(frozen=True)
class SearchResult:
    """
    A single result returned from a similarity search.
    Always carries the original text and metadata — never force the caller
    to do a secondary lookup.
    """

    chunk_id: str
    text: str
    score: float                     # Similarity score. Higher = more relevant. Range is provider-specific.
    metadata: Dict[str, Any]
    document_id: Optional[str] = None  # Extracted from metadata for convenience.


@dataclass(frozen=True)
class WriteResult:
    """
    Summary of a write (upsert) operation. Returned to the caller
    so the pipeline can log and observe what happened without
    needing to inspect provider internals.
    """

    total_requested: int
    total_written: int
    total_skipped: int               # Items that were malformed and dropped before hitting the provider.
    collection_name: str


@dataclass(frozen=True)
class VectorStoreStats:
    """
    Health/state snapshot of the vector store. Used by monitoring
    and health-check endpoints — not by business logic.
    """

    collection_name: str
    vector_count: int
    dimension: Optional[int] = None  # Some providers expose this, some don't.
    provider: str = ""               # e.g. "chromadb", "pinecone"