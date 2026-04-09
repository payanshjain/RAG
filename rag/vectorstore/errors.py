"""
rag/vectorstore/errors.py

Typed exception hierarchy for the vector store layer.
Mirrors the pattern established in rag/embedding/errors.py for consistency.

Design rule: every exception carries context. Never raise a bare RuntimeError
from this module. Callers should be able to catch specific failure modes
without parsing error messages.
"""


class VectorStoreError(RuntimeError):
    """Base exception for all vector store failures."""


class VectorStoreConnectionError(VectorStoreError):
    """Could not establish or maintain a connection to the vector store backend."""


class VectorStoreWriteError(VectorStoreError):
    """A write (upsert) operation failed."""


class VectorStoreReadError(VectorStoreError):
    """A read (search/query) operation failed."""


class VectorStoreDeleteError(VectorStoreError):
    """A delete operation failed."""


class VectorStoreConfigError(VectorStoreError):
    """Invalid or missing configuration for a vector store provider."""


class VectorStoreHealthCheckError(VectorStoreError):
    """The vector store backend reported unhealthy or is unreachable."""