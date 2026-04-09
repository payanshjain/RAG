"""
rag/retrieval/errors.py

Typed exception hierarchy for the retrieval layer.
Follows the same pattern as embedding/errors.py and vectorstore/errors.py.
"""


class RetrievalError(RuntimeError):
    """Base exception for all retrieval failures."""


class RetrieverError(RetrievalError):
    """A retriever (dense, sparse, hybrid) failed."""


class RerankerError(RetrievalError):
    """A reranker failed."""


class QueryProcessingError(RetrievalError):
    """Query preprocessing or classification failed."""


class EmbeddingServiceError(RetrievalError):
    """The embedding service (needed for dense retrieval) failed."""