"""
rag/retrieval/registry.py

Factory to build the entire retrieval service from config.

Similar to vectorstore/registry.py: one function call builds everything.
"""

import logging
from typing import Dict

from rag.ingestion.embedding.base import EmbeddingService
from rag.vectorstore import VectorStore

from .base import Reranker, Retriever
from .config import RetrievalConfig
from .dense import DenseRetriever
from .hybrid import HybridRetriever
from .query_processor import QueryProcessor
try:
    from .reranker.cohere import CohereReranker
except ImportError:
    CohereReranker = None

try:
    from .reranker.cross_encoder import CrossEncoderReranker
except ImportError:
    CrossEncoderReranker = None

from .router import QueryRouter
from .service import RetrievalService
from .sparse import BM25Retriever

logger = logging.getLogger(__name__)


def build_retrieval_service(
    vector_store: VectorStore,
    embedding_service: EmbeddingService,
    config: RetrievalConfig,
) -> RetrievalService:
    """
    Build a fully-configured RetrievalService.
    
    Args:
        vector_store: The vector store to retrieve from
        embedding_service: For embedding queries (dense retrieval)
        config: Retrieval configuration
        
    Returns:
        A ready-to-use RetrievalService instance
    """
    logger.info("Building RetrievalService from config...")

    # Build retrievers
    retrievers: Dict[str, Retriever] = {}

    # Dense retriever
    dense = DenseRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        config=config.dense,
    )
    retrievers["dense"] = dense

    # Sparse retriever (BM25)
    sparse = BM25Retriever(
        vector_store=vector_store,
        config=config.sparse,
    )
    retrievers["sparse"] = sparse

    # Hybrid retriever
    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse,
        config=config.hybrid,
    )
    retrievers["hybrid"] = hybrid

    # Build rerankers
    rerankers: Dict[str, Reranker] = {}

    if config.cross_encoder:
        if CrossEncoderReranker is None:
            logger.warning("CrossEncoder reranker configured but sentence-transformers is not installed. Skipping.")
        else:
            rerankers["cross_encoder"] = CrossEncoderReranker(config=config.cross_encoder)

    if config.cohere:
        if CohereReranker is None:
            logger.warning("Cohere reranker configured but cohere package is not installed. Skipping.")
        else:
            rerankers["cohere"] = CohereReranker(config=config.cohere)

    # Build query processor
    query_processor = QueryProcessor(config=config.query_processor)

    # Build router
    router = QueryRouter(config=config)

    # Assemble service
    service = RetrievalService(
        retrievers=retrievers,
        rerankers=rerankers,
        query_processor=query_processor,
        router=router,
        config=config,
        vector_store=vector_store,           
        embedding_service=embedding_service,
    )

    logger.info(
        "RetrievalService built | retrievers=%s rerankers=%s",
        list(retrievers.keys()),
        list(rerankers.keys()),
    )

    return service