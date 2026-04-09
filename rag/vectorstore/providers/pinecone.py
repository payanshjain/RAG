"""
rag/vectorstore/providers/pinecone.py

Pinecone implementation of the VectorStore interface.

Why Pinecone:
  - Managed, cloud-native vector database.
  - Scales automatically. No infra to manage in production.
  - Supports metadata filtering natively.

Design notes:
  - The Pinecone client (pinecone.Pinecone) is sync. We wrap every
    blocking call in asyncio.to_thread() to keep the pipeline non-blocking.
  - Pinecone upsert accepts tuples of (id, vector, metadata).
    We flatten our VectorRecord into that format.
  - Pinecone scores are cosine similarities in [0, 1] when using
    cosine metric — no conversion needed (unlike ChromaDB).
  - The `text` field is stored inside the metadata dict under the
    key "__text__". This is a convention we own — retrieval code must
    know to extract it from there.
"""

import asyncio
import logging
import time
from typing import List, Optional

from ..base import VectorStore
from ..config import PineconeConfig
from ..errors import (
    VectorStoreConnectionError,
    VectorStoreReadError,
    VectorStoreWriteError,
)
from ..models import SearchResult, VectorRecord, VectorStoreStats, WriteResult

logger = logging.getLogger(__name__)

# Sentinel key used to store the original chunk text inside Pinecone metadata.
# Pinecone has no native "document" field, so we embed text in metadata.
_TEXT_META_KEY = "__text__"


class PineconeVectorStore(VectorStore):
    """
    Pinecone-backed vector store.

    The caller is responsible for initialising the Pinecone client
    and passing in the index object. This keeps this class testable
    (you can pass a mock index) and keeps Pinecone SDK initialisation
    out of the class constructor.

    Usage:
        from pinecone import Pinecone
        pc = Pinecone(api_key=config.api_key)
        index = pc.Index(config.index_name)
        store = PineconeVectorStore(config=config, index=index)
    """

    def __init__(self, config: PineconeConfig, index: object) -> None:
        """
        Args:
            config: PineconeConfig with index_name, api_key, etc.
            index: a live Pinecone Index object (or a mock in tests).
        """
        self._config = config
        self._index = index
        logger.info("PineconeVectorStore initialised | index=%s", config.index_name)

    # ──────────────────────────────────────────────
    # Public interface
    # ──────────────────────────────────────────────

    async def upsert(self, records: List[VectorRecord]) -> WriteResult:
        """
        Upsert into Pinecone. Idempotent by ID.
        Pinecone's native upsert overwrites on ID collision.
        """
        if not records:
            raise ValueError("upsert called with an empty records list")

        start = time.perf_counter()
        vectors = self._to_pinecone_vectors(records)

        try:
            # Pinecone upsert is sync — run in thread to not block the event loop.
            await asyncio.to_thread(
                self._index.upsert,
                vectors=vectors,
            )
        except Exception as exc:
            raise VectorStoreWriteError(
                f"Pinecone upsert failed for {len(records)} records"
            ) from exc

        elapsed = time.perf_counter() - start
        logger.info(
            "Pinecone upsert done | written=%d | elapsed=%.3fs",
            len(records),
            elapsed,
        )

        return WriteResult(
            total_requested=len(records),
            total_written=len(records),
            total_skipped=0,
            collection_name=self._config.index_name,
        )

    async def search(
        self,
        query_vector: List[float],
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> List[SearchResult]:
        """
        Search Pinecone. metadata_filter uses Pinecone's filter syntax:
            {"source": {"$eq": "pdf"}}
        See Pinecone docs for full filter grammar.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        start = time.perf_counter()

        try:
            raw = await asyncio.to_thread(
                self._index.query,
                vector=query_vector,
                top_k=top_k,
                filter=metadata_filter,
                include_metadata=True,
            )
        except Exception as exc:
            raise VectorStoreReadError("Pinecone search failed") from exc

        elapsed = time.perf_counter() - start
        logger.info("Pinecone search done | top_k=%d | elapsed=%.3fs", top_k, elapsed)

        return self._parse_search_results(raw)

    async def delete(self, ids: List[str]) -> int:
        """
        Delete by ID from Pinecone.
        Pinecone does not return a count of deleted IDs, so we return
        len(ids) as the requested count. Caller should treat this as
        "attempted", not "confirmed".
        """
        if not ids:
            return 0

        try:
            await asyncio.to_thread(self._index.delete, ids=ids)
        except Exception as exc:
            raise VectorStoreWriteError(f"Pinecone delete failed for {len(ids)} ids") from exc

        logger.info("Pinecone delete | requested=%d", len(ids))
        return len(ids)

    async def stats(self) -> VectorStoreStats:
        """Fetch index stats from Pinecone."""
        try:
            description = await asyncio.to_thread(self._index.describe_index_stats)
            total = description.get("total_vector_count", 0)
        except Exception:
            total = -1   # signal that we couldn't fetch stats

        return VectorStoreStats(
            collection_name=self._config.index_name,
            vector_count=total,
            provider="pinecone",
        )

    async def health_check(self) -> bool:
        """Probe Pinecone. Never raises."""
        try:
            await asyncio.to_thread(self._index.describe_index_stats)
            return True
        except Exception:
            logger.warning("Pinecone health check failed")
            return False

    # ──────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────

    @staticmethod
    def _to_pinecone_vectors(
        records: List[VectorRecord],
    ) -> List[tuple[str, List[float], dict]]:
        """
        Pinecone upsert expects a list of (id, vector, metadata) tuples.
        We inject the chunk text into metadata under a reserved key.
        """
        out: List[tuple[str, List[float], dict]] = []
        for rec in records:
            meta = {**rec.metadata, _TEXT_META_KEY: rec.text}
            out.append((rec.id, rec.vector, meta))
        return out

    @staticmethod
    def _parse_search_results(raw: object) -> List[SearchResult]:
        """
        Pinecone query() returns a Matches object. Each match has:
            .id, .score, .metadata
        Score is already cosine similarity — no conversion needed.
        """
        results: List[SearchResult] = []

        for match in raw.matches:
            meta = match.metadata or {}
            text = meta.pop(_TEXT_META_KEY, "")   # extract and remove our internal key

            results.append(SearchResult(
                chunk_id=match.id,
                text=text,
                score=round(match.score, 6),
                metadata=meta,
                document_id=meta.get("document_id"),
            ))

        return results