"""
rag/retrieval/reranker/cross_encoder.py

Cross-encoder reranker using sentence-transformers.

Cross-encoders directly score (query, document) pairs, unlike
bi-encoders (embeddings) which score them indirectly via vector similarity.
This makes them much more accurate but also much slower.

We only run the cross-encoder on the top-K candidates from the retriever,
not on the entire corpus.
"""

import logging
import time
from typing import List

from sentence_transformers import CrossEncoder

from ..base import Reranker
from ..config import CrossEncoderRerankerConfig
from ..errors import RerankerError
from ..models import Query, RetrievalResult

logger = logging.getLogger(__name__)


class CrossEncoderReranker(Reranker):
    """
    Reranker using a cross-encoder model from sentence-transformers.
    
    Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
      - Fast (6-layer MiniLM)
      - Trained on MS MARCO passage ranking
      - Good quality for general-purpose reranking
    """

    def __init__(self, config: CrossEncoderRerankerConfig) -> None:
        self._config = config
        
        try:
            self._model = CrossEncoder(config.model_name, max_length=512)
        except Exception as exc:
            raise RerankerError(
                f"Failed to load cross-encoder model: {config.model_name}"
            ) from exc

        logger.info("CrossEncoderReranker loaded | model=%s", config.model_name)

    async def rerank(
        self,
        query: Query,
        results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        Rerank results using the cross-encoder.
        
        The model scores each (query, chunk_text) pair.
        Higher score = more relevant.
        """
        if not results:
            return []

        if len(results) <= top_k:
            # Already fewer results than requested — just score and sort
            return await self._score_and_sort(query, results, top_k)

        # We have more results than top_k — score all, then take top-k
        return await self._score_and_sort(query, results, top_k)

    async def _score_and_sort(
        self,
        query: Query,
        results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """Score all results and return top-k by rerank score."""
        start = time.perf_counter()

        # Build (query, doc) pairs
        pairs = [(query.text, r.text) for r in results]

        # Run cross-encoder inference
        # This is CPU-bound and synchronous. Run in a thread to not block event loop.
        import asyncio
        scores = await asyncio.to_thread(self._model.predict, pairs)

        # Attach rerank scores to results
        reranked: List[RetrievalResult] = []
        for result, score in zip(results, scores):
            reranked.append(RetrievalResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=result.score,           # Keep original retrieval score
                metadata=result.metadata,
                document_id=result.document_id,
                rerank_score=float(score),    # Add rerank score
            ))

        # Sort by rerank score descending
        reranked_sorted = sorted(reranked, key=lambda r: r.rerank_score, reverse=True)
        final = reranked_sorted[:top_k]

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "Cross-encoder reranking complete | input=%d top_k=%d | time=%.2fms",
            len(results),
            top_k,
            elapsed,
        )

        return final