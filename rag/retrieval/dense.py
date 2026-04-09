"""
rag/retrieval/dense.py

Dense retrieval: pure vector similarity search.
Uses the embedding service to convert the query to a vector,
then searches the vector store.
"""

import logging
import time
from typing import List

from rag.ingestion.embedding.base import EmbeddingService
from rag.ingestion.models import Chunk
from rag.vectorstore import VectorStore

from .base import Retriever
from .config import DenseRetrieverConfig
from .errors import EmbeddingServiceError, RetrieverError
from .models import Query, RetrievalResult

logger = logging.getLogger(__name__)


class DenseRetriever(Retriever):
    """
    Dense retrieval using vector similarity.
    
    Workflow:
      1. Embed the query using the embedding service
      2. Search the vector store with that embedding
      3. Convert vector store results → RetrievalResult
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        config: DenseRetrieverConfig,
    ) -> None:
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._config = config

    async def retrieve(self, query: Query, top_k: int) -> List[RetrievalResult]:
        """Run dense retrieval."""
        start = time.perf_counter()

        # Step 1: Embed the query
        try:
            # The embedding service expects List[Chunk], but we have a query string.
            # Wrap it in a fake Chunk so we can reuse the service.
            from uuid import uuid4
            fake_chunk = Chunk(
                id=uuid4(),
                document_id=uuid4(),
                text=query.text,
                metadata={},
            )
            embedded = await self._embedding_service.embed_chunks([fake_chunk])
            query_vector = embedded[0].embedding
        except Exception as exc:
            raise EmbeddingServiceError("Failed to embed query") from exc

        # Step 2: Search the vector store
        try:
            search_results = await self._vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
            )
        except Exception as exc:
            raise RetrieverError("Dense retrieval failed") from exc

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "Dense retrieval complete | top_k=%d | results=%d | time=%.2fms",
            top_k,
            len(search_results),
            elapsed,
        )

        # Step 3: Convert to RetrievalResult
        return [
            RetrievalResult(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.score,
                metadata=r.metadata,
                document_id=r.document_id,
            )
            for r in search_results
        ]