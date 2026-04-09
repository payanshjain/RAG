"""
rag/vectorstore/base.py

Abstract interface that every vector store provider must implement.
Nothing in the system should ever hold a reference to a concrete provider class —
only to this base. That is what makes providers swappable at config time.

Design rules:
  - Every method is async. Even ChromaDB (which is sync internally) is wrapped.
    This keeps the pipeline uniform and lets us swap in cloud providers
    without rewriting calling code.
  - upsert is idempotent. Calling it twice with the same IDs must not
    create duplicates. This is a hard contract.
  - search returns a bounded list. The caller always specifies top_k.
  - health_check must never raise — it returns a bool.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from .models import SearchResult, VectorRecord, VectorStoreStats, WriteResult


class VectorStore(ABC):

    @abstractmethod
    async def upsert(self, records: List[VectorRecord]) -> WriteResult:
        """
        Write or update vector records in the store.

        Contract:
          - Idempotent: records with an existing ID are overwritten, not duplicated.
          - records must not be empty. Raise ValueError if it is.
          - Returns a WriteResult summarising what happened.
        """

    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> List[SearchResult]:
        """
        Run a nearest-neighbour search against the store.

        Args:
            query_vector: the dense vector to search with. Must match the
                          dimensionality of vectors already in the store.
            top_k: how many results to return. Must be >= 1.
            metadata_filter: optional provider-specific filter dict applied
                             to metadata fields. None = no filter.

        Returns:
            List of SearchResult, ordered by descending score.
            May return fewer than top_k results if the store has fewer vectors.
        """

    @abstractmethod
    async def delete(self, ids: List[str]) -> int:
        """
        Delete vector records by ID.

        Returns the number of records actually deleted.
        IDs that don't exist are silently ignored — this is not an error.
        """

    @abstractmethod
    async def stats(self) -> VectorStoreStats:
        """Return a snapshot of the current state of the store."""

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Probe the backend. Returns True if reachable and operational.
        Must NEVER raise an exception — catch everything internally.
        """