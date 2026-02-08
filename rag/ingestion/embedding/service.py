# rag/embedding/service.py
import asyncio
import logging
from typing import List

from .base import EmbeddingService
from .batching import batch
from .cost import CostTracker
from .errors import EmbeddingError
from .providers.base import EmbeddingProvider
from rag.ingestion.models import Chunk, EmbeddedChunk

logger = logging.getLogger(__name__)


class DefaultEmbeddingService(EmbeddingService):
    def __init__(
        self,
        provider: EmbeddingProvider,
        batch_size: int,
        max_retries: int,
        cost_tracker: CostTracker,
    ) -> None:
        self._provider = provider
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._cost_tracker = cost_tracker

    async def embed_chunks(self, chunks: List[Chunk]) -> List[EmbeddedChunk]:
        embedded: List[EmbeddedChunk] = []
        failed_batches: List[int] = []  # FIX: track which batches failed

        for batch_idx, chunk_batch in enumerate(batch(chunks, self._batch_size)):
            texts = [c.text for c in chunk_batch]

            try:
                embeddings = await self._embed_with_retry(texts)
            except RuntimeError:
                # FIX: isolate failure — log and skip this batch, don't crash
                logger.error("Batch %d failed after retries. Skipping.", batch_idx)
                failed_batches.append(batch_idx)
                continue

            for chunk, vector in zip(chunk_batch, embeddings):
                self._cost_tracker.record(tokens=len(chunk.text.split()))
                embedded.append(
                    EmbeddedChunk(chunk=chunk, embedding=vector)
                )

        logger.info(
            "Embedding completed | chunks=%d | failed_batches=%d | cost=%s",
            len(embedded),
            len(failed_batches),
            self._cost_tracker.snapshot(),
        )
        return embedded

    async def _embed_with_retry(self, texts: List[str]) -> List[List[float]]:
        last_error: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                return await self._provider.embed(texts)

            except (EmbeddingError, Exception) as e:  # FIX: catch all exceptions for retry
                last_error = e
                logger.warning(
                    "Embedding attempt %d failed: %s",
                    attempt,
                    str(e),
                )
                await asyncio.sleep(2 ** attempt)

        raise RuntimeError(
            f"Embedding failed after {self._max_retries} retries"
        ) from last_error