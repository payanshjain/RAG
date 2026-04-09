"""
rag/vectorstore/providers/chromadb.py

ChromaDB implementation of the VectorStore interface.

Why ChromaDB:
  - Runs locally with zero external dependencies (no server, no API key).
  - Perfect for local development, CI, and manual sanity checks.
  - Persistent mode writes to disk; ephemeral mode is in-memory only.

Design rules applied here:
  - All public methods are async, but ChromaDB is sync internally.
    We run sync calls directly (they are fast, local I/O) rather than
    spawning threads. If you swap this for a remote ChromaDB server,
    wrap in asyncio.to_thread().
  - Metadata stored in ChromaDB must be flat (no nested dicts, no None values).
    We sanitize before every write.
  - The `documents` field in ChromaDB stores the raw text alongside the vector,
    so we never need a secondary lookup on search.
"""

import logging
import time
from typing import List, Optional

import chromadb
from chromadb.config import Settings

from ..base import VectorStore
from ..config import ChromaDBConfig
from ..errors import (
    VectorStoreConnectionError,
    VectorStoreHealthCheckError,
    VectorStoreReadError,
    VectorStoreWriteError,
)
from ..models import SearchResult, VectorRecord, VectorStoreStats, WriteResult

logger = logging.getLogger(__name__)


class ChromaDBVectorStore(VectorStore):
    """
    ChromaDB-backed vector store.

    Lifecycle:
        store = ChromaDBVectorStore(config)
        await store.upsert(records)
        results = await store.search(query_vector, top_k=5)
    """

    def __init__(self, config: ChromaDBConfig) -> None:
        self._config = config
        self._client = self._build_client()
        self._collection = self._client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},   # cosine similarity — scores in [0, 1], higher = more similar
        )
        logger.info(
            "ChromaDBVectorStore initialised | collection=%s | persist=%s",
            config.collection_name,
            config.persist_directory or "in-memory",
        )

    async def upsert(self, records: List[VectorRecord]) -> WriteResult:
        """
        Upsert records into ChromaDB.
        Idempotent: existing IDs are overwritten silently.
        """
        if not records:
            raise ValueError("upsert called with an empty records list")

        start = time.perf_counter()

        ids, vectors, metadatas, documents = self._decompose(records)

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=vectors,
                metadatas=metadatas,
                documents=documents,
            )
        except Exception as exc:
            raise VectorStoreWriteError(
                f"ChromaDB upsert failed for {len(records)} records"
            ) from exc

        elapsed = time.perf_counter() - start
        logger.info(
            "ChromaDB upsert done | written=%d | elapsed=%.3fs",
            len(records),
            elapsed,
        )
        return WriteResult(
            total_requested=len(records),
            total_written=len(records),
            total_skipped=0,
            collection_name=self._config.collection_name,
        )

    async def search(
        self,
        query_vector: List[float],
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> List[SearchResult]:
        """
        Nearest-neighbour search. Returns results sorted by descending score.

        ChromaDB returns distances, not similarities. For cosine space:
            similarity = 1 - distance
        We convert here so the caller always sees a similarity score.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        start = time.perf_counter()

        try:
            raw = self._collection.query(
                query_embeddings=[query_vector],
                n_results=top_k,
                where=metadata_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreReadError("ChromaDB search failed") from exc

        elapsed = time.perf_counter() - start
        logger.info("ChromaDB search done | top_k=%d | elapsed=%.3fs", top_k, elapsed)

        return self._parse_search_results(raw)

    async def delete(self, ids: List[str]) -> int:
        """Delete by ID. Returns count of IDs that were actually present."""
        if not ids:
            return 0

        # ChromaDB has no native "count deleted" — we check existence first.
        existing = set(self._collection.get(ids=ids)["ids"])
        to_delete = [id_ for id_ in ids if id_ in existing]

        if to_delete:
            self._collection.delete(ids=to_delete)

        logger.info("ChromaDB delete | requested=%d | actually_deleted=%d", len(ids), len(to_delete))
        return len(to_delete)

    async def stats(self) -> VectorStoreStats:
        return VectorStoreStats(
            collection_name=self._config.collection_name,
            vector_count=self._collection.count(),
            provider="chromadb",
        )

    async def health_check(self) -> bool:
        """Probe ChromaDB. Never raises."""
        try:
            self._client.heartbeat()
            return True
        except Exception:
            logger.warning("ChromaDB health check failed")
            return False

    def _build_client(self) -> chromadb.ClientAPI:
        """Build ChromaDB client with new API."""
        try:
            # NEW API - PersistentClient replaces deprecated Client
            return chromadb.PersistentClient(
                path=self._config.persist_directory,
                settings=chromadb.Settings(
                    anonymized_telemetry=False,
                ),
            )
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to connect to ChromaDB | persist_dir={self._config.persist_directory}"
            ) from exc

    @staticmethod
    def _sanitize_metadata(metadata: dict) -> dict:
        """
        ChromaDB metadata must be flat: no nested dicts, no None, no lists.
        We stringify anything that isn't a native scalar type.
        """
        sanitized: dict = {}
        for key, value in metadata.items():
            if value is None:
                continue                          # drop None — ChromaDB rejects it
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)       # UUID, datetime, etc → str
        return sanitized

    def _decompose(
        self, records: List[VectorRecord]
    ) -> tuple[List[str], List[List[float]], List[dict], List[str]]:
        """
        Split a list of VectorRecords into the four parallel lists
        that ChromaDB's upsert() expects: ids, embeddings, metadatas, documents.
        """
        ids: List[str] = []
        vectors: List[List[float]] = []
        metadatas: List[dict] = []
        documents: List[str] = []

        for record in records:
            ids.append(record.id)
            vectors.append(record.vector)
            metadatas.append(self._sanitize_metadata(record.metadata))
            documents.append(record.text)

        return ids, vectors, metadatas, documents

    @staticmethod
    def _parse_search_results(raw: dict) -> List[SearchResult]:
        """
        ChromaDB query() returns a nested structure. Flatten it into
        our SearchResult type. Convert distance → similarity.
        """
        results: List[SearchResult] = []

        # ChromaDB wraps everything in an extra list layer (one per query vector).
        # We always pass exactly one query vector, so we take index [0].
        ids = raw["ids"][0] if raw["ids"] else []
        distances = raw["distances"][0] if raw["distances"] else []
        documents = raw["documents"][0] if raw["documents"] else []
        metadatas = raw["metadatas"][0] if raw["metadatas"] else []

        for chunk_id, distance, text, meta in zip(ids, distances, documents, metadatas):
            similarity = 1.0 - distance   # cosine: similarity = 1 - distance

            results.append(SearchResult(
                chunk_id=chunk_id,
                text=text,
                score=round(similarity, 6),
                metadata=meta or {},
                document_id=meta.get("document_id") if meta else None,
            ))

        return results