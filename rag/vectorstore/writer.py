"""
rag/vectorstore/writer.py

The bridge between the ingestion pipeline and the vector store layer.

This is the ONLY file in rag/vectorstore/ that imports from rag/ingestion/.
It implements the VectorIndexWriter interface that pipeline.py expects,
and translates EmbeddedChunk objects into VectorRecord objects that
the VectorStore understands.

Why a separate file:
  - Keeps the vectorstore module self-contained except for this one seam.
  - The translation logic (EmbeddedChunk → VectorRecord) lives in exactly
    one place. If the ingestion models ever change, only this file changes.
  - Batching lives here, not in the providers. Providers are dumb — they
    write what they're given. This layer decides HOW MUCH to give them.
"""

import logging
import time
from typing import List

from rag.ingestion.interfaces import VectorIndexWriter
from rag.ingestion.models import EmbeddedChunk

from .base import VectorStore
from .models import VectorRecord, WriteResult

logger = logging.getLogger(__name__)


class VectorStoreWriter(VectorIndexWriter):
    """
    Implements VectorIndexWriter so it can be dropped directly into
    IngestionPipeline as the index_writer argument.

    Args:
        store: any VectorStore implementation (ChromaDB, Pinecone, etc.)
        batch_size: how many records to upsert per call to store.upsert().
                    Loaded from VectorStoreConfig — never hardcoded here.
    """

    def __init__(self, store: VectorStore, batch_size: int) -> None:
        self._store = store
        self._batch_size = batch_size

    async def write(self, items: List[EmbeddedChunk]) -> None:
        """
        Entry point called by IngestionPipeline.run().

        Translates EmbeddedChunks → VectorRecords, batches them,
        and upserts. Logs a summary at the end.

        Edge cases handled:
          - Empty items list: logs a warning and returns immediately.
          - Individual record translation failure: logs and skips that record,
            does NOT abort the entire write.
        """
        if not items:
            logger.warning("VectorStoreWriter.write() called with empty list. Nothing to do.")
            return

        start = time.perf_counter()
        records, skipped = self._translate(items)

        if not records:
            logger.warning(
                "All %d items failed translation. Nothing written.",
                len(items),
            )
            return

        total_written = 0

        # Batch the records before sending to the provider.
        for batch in self._batched(records, self._batch_size):
            result: WriteResult = await self._store.upsert(batch)
            total_written += result.total_written

        elapsed = time.perf_counter() - start
        logger.info(
            "VectorStoreWriter complete | requested=%d | translated=%d | skipped=%d | written=%d | elapsed=%.3fs",
            len(items),
            len(records),
            skipped,
            total_written,
            elapsed,
        )

    # ──────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────

    @staticmethod
    def _translate(items: List[EmbeddedChunk]) -> tuple[List[VectorRecord], int]:
        """
        Convert EmbeddedChunk → VectorRecord.

        Returns:
            (list of valid records, count of items that failed translation)

        Why per-item error handling:
          A single malformed chunk (e.g. empty text, bad metadata) should
          never kill the entire batch. Log it, skip it, keep going.
        """
        records: List[VectorRecord] = []
        skipped = 0

        for item in items:
            try:
                if not item.chunk.text.strip():
                    raise ValueError("Chunk text is empty or whitespace-only")

                if not item.embedding:
                    raise ValueError("Embedding vector is empty")

                record = VectorRecord(
                    id=str(item.chunk.id),
                    vector=item.embedding,
                    metadata={
                        **item.chunk.metadata,
                        "document_id": str(item.chunk.document_id),
                        "chunk_id": str(item.chunk.id),
                    },
                    text=item.chunk.text,
                )
                records.append(record)

            except Exception as exc:
                logger.warning(
                    "Translation failed for chunk %s: %s. Skipping.",
                    item.chunk.id,
                    exc,
                )
                skipped += 1

        return records, skipped

    @staticmethod
    def _batched(records: List[VectorRecord], size: int) -> List[List[VectorRecord]]:
        """Split a flat list into batches of at most `size`."""
        return [records[i:i + size] for i in range(0, len(records), size)]