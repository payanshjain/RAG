"""
rag/retrieval/

Public API of the retrieval module.
"""

from .base import Reranker, Retriever
from .config import (
    CohereRerankerConfig,
    CrossEncoderRerankerConfig,
    DenseRetrieverConfig,
    HybridRetrieverConfig,
    QueryProcessorConfig,
    RetrievalConfig,
    SparseRetrieverConfig,
)
from .dense import DenseRetriever
from .errors import (
    EmbeddingServiceError,
    QueryProcessingError,
    RerankerError,
    RetrieverError,
    RetrievalError,
)
from .hybrid import HybridRetriever
from .models import Query, QueryType, RetrievalContext, RetrievalResult, RetrievalStrategy
from .query_processor import QueryProcessor
try:
    from .reranker.cohere import CohereReranker
except ImportError:
    CohereReranker = None  # cohere not installed

try:
    from .reranker.cross_encoder import CrossEncoderReranker
except ImportError:
    CrossEncoderReranker = None  # sentence-transformers not installed
from .registry import build_retrieval_service
from .router import QueryRouter
from .service import RetrievalService
from .sparse import BM25Retriever

__all__ = [
    # Core
    "RetrievalService",
    "build_retrieval_service",
    # Retrievers
    "Retriever",
    "DenseRetriever",
    "BM25Retriever",
    "HybridRetriever",
    # Rerankers
    "Reranker",
    "CrossEncoderReranker",
    "CohereReranker",
    # Models
    "Query",
    "QueryType",
    "RetrievalResult",
    "RetrievalContext",
    "RetrievalStrategy",
    # Config
    "RetrievalConfig",
    "DenseRetrieverConfig",
    "SparseRetrieverConfig",
    "HybridRetrieverConfig",
    "CrossEncoderRerankerConfig",
    "CohereRerankerConfig",
    "QueryProcessorConfig",
    # Utils
    "QueryProcessor",
    "QueryRouter",
    # Errors
    "RetrievalError",
    "RetrieverError",
    "RerankerError",
    "QueryProcessingError",
    "EmbeddingServiceError",
]