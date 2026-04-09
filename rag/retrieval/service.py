"""
rag/retrieval/service.py

RetrievalService: the main entry point for the retrieval layer.

This is what the generation layer (and tests) interact with.
It orchestrates the full pipeline:
  1. Process the raw query
  2. Route to the right retrieval strategy
  3. Run retrieval
  4. Optionally rerank
  5. Return a RetrievalContext with results + metadata
"""

import logging
import time
from typing import Dict, Optional

from .base import Reranker, Retriever
from .config import RetrievalConfig
from .errors import RetrievalError
from .models import Query, RetrievalContext, RetrievalResult, RetrievalStrategy
from .query_processor import QueryProcessor
from .router import QueryRouter

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Main retrieval service.
    
    Usage:
        service = RetrievalService(
            retrievers={...},
            rerankers={...},
            query_processor=...,
            router=...,
            config=...,
        )
        
        context = await service.retrieve("What is a neural network?")
        # context.results contains the top-K results
    """

    def __init__(
        self,
        retrievers: Dict[str, Retriever],
        rerankers: Dict[str, Reranker],
        query_processor: QueryProcessor,
        router: QueryRouter,
        config: RetrievalConfig,
        vector_store=None,           # ← ADD
        embedding_service=None,      # ← ADD
    ) -> None:
        self._retrievers = retrievers
        self._rerankers = rerankers
        self._query_processor = query_processor
        self._router = router
        self._config = config
        self._vector_store = vector_store            # ← ADD
        self._embedding_service = embedding_service  # ← ADD

    async def retrieve(
        self,
        raw_query: str,
        top_k: Optional[int] = None,
        force_strategy: Optional[str] = None,
        force_rerank: Optional[bool] = None,
    ) -> RetrievalContext:
        start = time.perf_counter()

        # Step 1: Process query
        query = self._query_processor.process(raw_query)

        # Step 2: Route (unless overridden)
        if force_strategy:
            strategy_name = force_strategy
            use_rerank = force_rerank if force_rerank is not None else self._config.use_reranking
        else:
            strategy_enum, use_rerank = self._router.route(query)
            strategy_name = strategy_enum.value
            if force_rerank is not None:
                use_rerank = force_rerank

        # Step 3: Select retriever
        retriever = self._retrievers.get(strategy_name)
        if retriever is None:
            raise RetrievalError(
                f"No retriever found for strategy: {strategy_name}. "
                f"Available: {list(self._retrievers.keys())}"
            )

        # Step 4: Run retrieval
        retriever_top_k = self._get_retriever_top_k(strategy_name)
        retrieval_start = time.perf_counter()
        results = await retriever.retrieve(query, top_k=retriever_top_k)
        retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000

        # Step 5: Optionally rerank
        reranking_time_ms = 0.0
        final_top_k = top_k or self._get_reranker_top_k()
        final_strategy = RetrievalStrategy(strategy_name)

        if use_rerank and results:
            reranker = self._rerankers.get(self._config.reranker_provider)
            if reranker is None:
                logger.warning(
                    "Reranking requested but no reranker for provider: %s. Skipping.",
                    self._config.reranker_provider,
                )
            else:
                rerank_start = time.perf_counter()
                results = await reranker.rerank(query, results, top_k=final_top_k)
                reranking_time_ms = (time.perf_counter() - rerank_start) * 1000
                final_strategy = RetrievalStrategy.HYBRID_RERANKED  # Indicate reranking was used
        else:
            # No reranking — just take top-k from retrieval results
            results = results[:final_top_k]

        total_time_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Retrieval complete | strategy=%s rerank=%s | results=%d | total_time=%.2fms",
            strategy_name,
            use_rerank,
            len(results),
            total_time_ms,
        )

        return RetrievalContext(
            query=query,
            results=results,
            strategy=final_strategy,
            total_retrieved=retriever_top_k,
            total_returned=len(results),
            retrieval_time_ms=retrieval_time_ms,
            reranking_time_ms=reranking_time_ms,
        )

    def _get_retriever_top_k(self, strategy: str) -> int:
        """Get the configured top_k for a given retrieval strategy."""
        if strategy == "dense":
            return self._config.dense.top_k
        elif strategy == "sparse":
            return self._config.sparse.top_k
        elif strategy == "hybrid":
            return self._config.hybrid.top_k
        return 20  # Safe default

    def _get_reranker_top_k(self) -> int:
        """Get the configured top_k for the active reranker."""
        if self._config.reranker_provider == "cross_encoder" and self._config.cross_encoder:
            return self._config.cross_encoder.top_k
        elif self._config.reranker_provider == "cohere" and self._config.cohere:
            return self._config.cohere.top_k
        return 5  # Safe default
