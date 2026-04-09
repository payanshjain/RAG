"""
rag/retrieval/reranker/cohere.py

Cohere Rerank API-based reranker.
Production-grade, state-of-the-art quality.

Requires a Cohere API key.
"""

import logging
import time
from typing import List

import cohere

from ..base import Reranker
from ..config import CohereRerankerConfig
from ..errors import RerankerError
from ..models import Query, RetrievalResult

logger = logging.getLogger(__name__)


class CohereReranker(Reranker):
    """
    Reranker using Cohere's Rerank API.
    
    Higher quality than local cross-encoders, but:
      - Requires API key
      - Costs money per request
      - Network latency
    
    Use this in production. Use CrossEncoderReranker for local dev.
    """

    def __init__(self, config: CohereRerankerConfig) -> None:
        self._config = config
        self._client = cohere.Client(api_key=config.api_key)
        logger.info("CohereReranker initialised | model=%s", config.model)

    async def rerank(
        self,
        query: Query,
        results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """Rerank using Cohere API."""
        if not results:
            return []

        start = time.perf_counter()

        # Cohere API expects a list of documents (strings)
        documents = [r.text for r in results]

        try:
            # Run rerank call in a thread (it's synchronous HTTP)
            import asyncio
            response = await asyncio.to_thread(
                self._client.rerank,
                query=query.text,
                documents=documents,
                model=self._config.model,
                top_n=top_k,
            )
        except Exception as exc:
            raise RerankerError("Cohere rerank API failed") from exc

        # Parse response
        # Cohere returns a list of RerankedDocument objects with:
        #   .index (into the input documents list)
        #   .relevance_score (float)
        
        reranked: List[RetrievalResult] = []
        for item in response.results:
            original = results[item.index]
            reranked.append(RetrievalResult(
                chunk_id=original.chunk_id,
                text=original.text,
                score=original.score,
                metadata=original.metadata,
                document_id=original.document_id,
                rerank_score=item.relevance_score,
            ))

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "Cohere reranking complete | input=%d top_k=%d | time=%.2fms",
            len(results),
            top_k,
            elapsed,
        )

        return reranked