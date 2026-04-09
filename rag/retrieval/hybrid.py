"""
rag/retrieval/hybrid.py

Hybrid retrieval: combines dense + sparse using Reciprocal Rank Fusion (RRF).

RRF formula:
    score(doc) = sum over all rankers of: 1 / (k + rank(doc))
    
Where k is a constant (typically 60) and rank is 1-indexed position.

Why RRF over weighted score fusion:
  - Robust to score scale differences between dense and sparse
  - No need to normalize scores
  - Works even when retrievers return different result sets
"""

import logging
import time
from collections import defaultdict
from typing import Dict, List

from .base import Retriever
from .config import HybridRetrieverConfig
from .errors import RetrieverError
from .models import Query, RetrievalResult

logger = logging.getLogger(__name__)


class HybridRetriever(Retriever):
    """
    Hybrid retrieval using RRF to fuse dense and sparse results.
    
    Runs both retrievers in parallel, then fuses their results.
    """

    def __init__(
        self,
        dense_retriever: Retriever,
        sparse_retriever: Retriever,
        config: HybridRetrieverConfig,
    ) -> None:
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._config = config

        # Validate weights
        total = config.dense_weight + config.sparse_weight
        if not (0.99 <= total <= 1.01):  # Allow tiny float error
            raise ValueError(
                f"dense_weight + sparse_weight must sum to 1.0, got {total}"
            )

    async def retrieve(self, query: Query, top_k: int) -> List[RetrievalResult]:
        """Run hybrid retrieval with RRF fusion."""
        start = time.perf_counter()

        # Run both retrievers in parallel
        import asyncio
        dense_task = asyncio.create_task(self._dense.retrieve(query, top_k))
        sparse_task = asyncio.create_task(self._sparse.retrieve(query, top_k))

        try:
            dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)
        except Exception as exc:
            raise RetrieverError("Hybrid retrieval failed") from exc

        # Fuse using RRF
        fused = self._reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            k=self._config.rrf_k,
            dense_weight=self._config.dense_weight,
            sparse_weight=self._config.sparse_weight,
        )

        # Take top-k from fused results
        fused_sorted = sorted(fused, key=lambda r: r.score, reverse=True)
        final = fused_sorted[:top_k]

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "Hybrid retrieval complete | dense=%d sparse=%d fused=%d top_k=%d | time=%.2fms",
            len(dense_results),
            len(sparse_results),
            len(fused_sorted),
            top_k,
            elapsed,
        )

        return final

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
        k: int,
        dense_weight: float,
        sparse_weight: float,
    ) -> List[RetrievalResult]:
        """
        Fuse two result sets using weighted Reciprocal Rank Fusion.
        
        Returns a deduplicated, scored list of all unique chunks
        from both result sets.
        """
        # Build maps: chunk_id -> (rank, result)
        dense_map: Dict[str, tuple[int, RetrievalResult]] = {
            r.chunk_id: (rank + 1, r) for rank, r in enumerate(dense_results)
        }
        sparse_map: Dict[str, tuple[int, RetrievalResult]] = {
            r.chunk_id: (rank + 1, r) for rank, r in enumerate(sparse_results)
        }

        # Compute RRF scores
        rrf_scores: Dict[str, float] = defaultdict(float)
        all_chunks: Dict[str, RetrievalResult] = {}

        # Dense contribution
        for chunk_id, (rank, result) in dense_map.items():
            rrf_scores[chunk_id] += dense_weight * (1.0 / (k + rank))
            all_chunks[chunk_id] = result

        # Sparse contribution
        for chunk_id, (rank, result) in sparse_map.items():
            rrf_scores[chunk_id] += sparse_weight * (1.0 / (k + rank))
            if chunk_id not in all_chunks:  # Prefer dense result if both exist
                all_chunks[chunk_id] = result

        # Build fused results with RRF scores
        fused: List[RetrievalResult] = []
        for chunk_id, rrf_score in rrf_scores.items():
            original = all_chunks[chunk_id]
            fused.append(RetrievalResult(
                chunk_id=original.chunk_id,
                text=original.text,
                score=rrf_score,
                metadata=original.metadata,
                document_id=original.document_id,
            ))

        return fused