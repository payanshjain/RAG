"""
rag/retrieval/models.py

Pure data contracts for the retrieval layer.
These are the ONLY types that cross module boundaries.
Frozen dataclasses — created once, never mutated.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class QueryType(Enum):
    """
    Classification of query intent.
    Used by the query router to decide retrieval strategy.
    """
    FACTOID = "factoid"           # Simple fact lookup: "What is X?"
    DEFINITION = "definition"     # "Define X", "Explain Y"
    COMPARISON = "comparison"     # "Compare X and Y"
    PROCEDURAL = "procedural"     # "How to do X?"
    EXPLORATORY = "exploratory"   # Open-ended, ambiguous
    UNKNOWN = "unknown"           # Could not classify


class RetrievalStrategy(Enum):
    """Which retrieval method was actually used."""
    DENSE = "dense"               # Pure vector similarity
    SPARSE = "sparse"             # Pure BM25 keyword
    HYBRID = "hybrid"             # Dense + Sparse fusion
    HYBRID_RERANKED = "hybrid_reranked"  # Hybrid + cross-encoder reranking


@dataclass(frozen=True)
class Query:
    """
    A processed query ready for retrieval.
    
    The raw user query goes through QueryProcessor and becomes this.
    """
    text: str                             # The cleaned, normalized query text
    query_type: QueryType = QueryType.UNKNOWN
    original_text: Optional[str] = None   # The raw input before cleaning (for logging)


@dataclass(frozen=True)
class RetrievalResult:
    """
    A single retrieved chunk.
    Always includes the text, score, and metadata.
    """
    chunk_id: str
    text: str
    score: float                          # Similarity/relevance score. Higher = better.
    metadata: Dict[str, Any] = field(default_factory=dict)
    document_id: Optional[str] = None     # Extracted from metadata for convenience
    rerank_score: Optional[float] = None  # Set if this result was reranked


@dataclass(frozen=True)
class RetrievalContext:
    """
    The output of the retrieval service.
    This is what gets passed to the generation layer.
    
    Contains:
      - The top-K results (post-reranking if applicable)
      - Metadata about how they were retrieved
      - Timing/observability info
    """
    query: Query
    results: List[RetrievalResult]
    strategy: RetrievalStrategy
    total_retrieved: int                  # Before reranking
    total_returned: int                   # After reranking (len(results))
    retrieval_time_ms: float              # Time spent in retriever
    reranking_time_ms: float = 0.0        # Time spent in reranker (0 if not used)