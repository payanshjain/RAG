"""
rag/retrieval/config.py

All retrieval configuration.
Zero hardcoded values anywhere else in the module.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DenseRetrieverConfig:
    """Config for dense (vector similarity) retrieval."""
    top_k: int = 20                       # How many results to retrieve


@dataclass(frozen=True)
class SparseRetrieverConfig:
    """Config for sparse (BM25) retrieval."""
    top_k: int = 20
    k1: float = 1.5                       # BM25 parameter: term frequency saturation
    b: float = 0.75                       # BM25 parameter: length normalization


@dataclass(frozen=True)
class HybridRetrieverConfig:
    """
    Config for hybrid retrieval (dense + sparse fusion).
    Uses Reciprocal Rank Fusion (RRF) to combine scores.
    """
    top_k: int = 20
    rrf_k: int = 60                       # RRF constant. 60 is the standard default.
    dense_weight: float = 0.7             # Weight for dense scores (0-1)
    sparse_weight: float = 0.3            # Weight for sparse scores (0-1)
    # Note: weights must sum to 1.0. Validated at runtime.


@dataclass(frozen=True)
class CrossEncoderRerankerConfig:
    """Config for cross-encoder reranker."""
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5                        # How many results to return after reranking
    batch_size: int = 16                  # How many (query, doc) pairs to score at once


@dataclass(frozen=True)
class CohereRerankerConfig:
    """Config for Cohere rerank API."""
    api_key: str                          # Load from env
    model: str = "rerank-english-v2.0"
    top_k: int = 5


@dataclass(frozen=True)
class QueryProcessorConfig:
    """Config for query preprocessing."""
    min_query_length: int = 3             # Queries shorter than this are rejected
    max_query_length: int = 512           # Truncate if longer
    lowercase: bool = True                # Normalize to lowercase


@dataclass(frozen=True)
class RetrievalConfig:
    """
    Top-level retrieval config.
    The service reads this and builds the appropriate components.
    """
    # Which retriever to use as the default
    default_strategy: str = "hybrid"      # "dense" | "sparse" | "hybrid"
    
    # Whether to use reranking by default
    use_reranking: bool = True
    reranker_provider: str = "cross_encoder"  # "cross_encoder" | "cohere"
    
    # Component configs
    dense: DenseRetrieverConfig = DenseRetrieverConfig()
    sparse: SparseRetrieverConfig = SparseRetrieverConfig()
    hybrid: HybridRetrieverConfig = HybridRetrieverConfig()
    cross_encoder: Optional[CrossEncoderRerankerConfig] = CrossEncoderRerankerConfig()
    cohere: Optional[CohereRerankerConfig] = None
    query_processor: QueryProcessorConfig = QueryProcessorConfig()