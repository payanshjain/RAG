import logging

from .config import RetrievalConfig
from .models import Query, QueryType, RetrievalStrategy

logger = logging.getLogger(__name__)


class QueryRouter:
    """
    Routes queries to the appropriate retrieval strategy.
    
    The router doesn't execute retrieval — it just decides WHICH
    strategy the service should use.
    """

    def __init__(self, config: RetrievalConfig) -> None:
        self._config = config

    def route(self, query: Query) -> tuple[RetrievalStrategy, bool]:
        """
        Decide the retrieval strategy for a query.
        
        Returns:
            (strategy, use_reranking)
            
        strategy: which retriever to use (dense, sparse, hybrid)
        use_reranking: whether to apply reranking after retrieval
        """
        query_type = query.query_type

        # Simple factoid: dense only, no rerank (fast)
        if query_type == QueryType.FACTOID:
            logger.debug("Routing FACTOID query → dense, no rerank")
            return RetrievalStrategy.DENSE, False

        # Comparison or exploratory: hybrid + rerank (high quality)
        if query_type in (QueryType.COMPARISON, QueryType.EXPLORATORY):
            logger.debug(
                "Routing %s query → hybrid + rerank",
                query_type.value.upper(),
            )
            return RetrievalStrategy.HYBRID, True

        # Definition or procedural: hybrid, optional rerank
        if query_type in (QueryType.DEFINITION, QueryType.PROCEDURAL):
            use_rerank = self._config.use_reranking
            logger.debug(
                "Routing %s query → hybrid, rerank=%s",
                query_type.value.upper(),
                use_rerank,
            )
            return RetrievalStrategy.HYBRID, use_rerank

        # Unknown: use config defaults
        default_strategy = {
            "dense": RetrievalStrategy.DENSE,
            "sparse": RetrievalStrategy.SPARSE,
            "hybrid": RetrievalStrategy.HYBRID,
        }.get(self._config.default_strategy, RetrievalStrategy.HYBRID)

        logger.debug(
            "Routing UNKNOWN query → %s, rerank=%s",
            default_strategy.value,
            self._config.use_reranking,
        )
        return default_strategy, self._config.use_reranking
