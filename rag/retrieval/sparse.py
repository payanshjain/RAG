"""
rag/retrieval/sparse.py

Sparse retrieval: BM25 keyword search.

Two implementations:
  1. Pinecone native (uses Pinecone's hybrid search with alpha=0 for pure sparse)
  2. rank-bm25 fallback (pure Python, works with any vector store)

The factory picks the right one based on the vector store type.
"""

import logging
import time
from typing import List

from rank_bm25 import BM25Okapi

from rag.vectorstore import VectorStore

from .base import Retriever
from .config import SparseRetrieverConfig
from .errors import RetrieverError
from .models import Query, RetrievalResult

logger = logging.getLogger(__name__)


class PineconeSparseRetriever(Retriever):
    """
    Sparse retrieval using Pinecone's native hybrid search.
    Set alpha=0 to get pure BM25 (no dense component).
    
    Note: This requires Pinecone to have sparse vectors indexed.
    See Pinecone docs on hybrid search for setup.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        config: SparseRetrieverConfig,
    ) -> None:
        self._vector_store = vector_store
        self._config = config

    async def retrieve(self, query: Query, top_k: int) -> List[RetrievalResult]:
        """
        Run sparse retrieval via Pinecone hybrid search.
        
        WARNING: This assumes the Pinecone index has been configured
        with sparse vector support. If not, this will fail.
        """
        start = time.perf_counter()

        # Pinecone hybrid search with alpha=0 means pure sparse (BM25).
        # We pass a dummy dense vector (all zeros) because Pinecone requires it.
        # The actual sparse search is done server-side.
        
        # TODO: Pinecone's Python SDK for hybrid search requires calling
        # index.query() with sparse_vector parameter. This is provider-specific
        # and we don't have a clean abstraction for it in VectorStore yet.
        # For now, raise NotImplementedError — the fallback will be used instead.
        
        raise NotImplementedError(
            "Pinecone sparse retrieval requires index-level configuration. "
            "Use BM25Retriever (rank-bm25) instead for now."
        )


class BM25Retriever(Retriever):
    """
    Sparse retrieval using rank-bm25 library.
    Works with any vector store.
    
    The BM25 index is built at init time by pulling all chunks from
    the vector store. This is fine for small-to-medium corpora (<100k chunks).
    For larger corpora, use Elasticsearch or Pinecone's native sparse.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        config: SparseRetrieverConfig,
    ) -> None:
        self._vector_store = vector_store
        self._config = config
        self._corpus: List[str] = []       # All chunk texts
        self._chunk_ids: List[str] = []    # Parallel list of chunk IDs
        self._metadata: List[dict] = []    # Parallel list of metadata
        self._bm25: BM25Okapi = None       # Built lazily

    async def _build_index(self) -> None:
        """
        Pull all chunks from the vector store and build a BM25 index.
        This is called once, lazily, on the first retrieval.
        """
        logger.info("Building BM25 index from vector store...")
        start = time.perf_counter()

        # Get all vectors from the store. We don't have a "scan all" method
        # in VectorStore, so we use stats() to get the count, then do a large query.
        # This is a workaround — ideally VectorStore would have a scan() method.
        
        stats = await self._vector_store.stats()
        total = stats.vector_count
        
        if total == 0:
            logger.warning("Vector store is empty. BM25 index will be empty.")
            self._bm25 = BM25Okapi([[]])
            return

        # Retrieve all chunks. We do a dummy search with a random vector.
        # This is inefficient but works as a one-time bootstrap.
        # TODO: Add a proper scan() method to VectorStore.
        
        import random
        dummy_vector = [random.random() for _ in range(768)]  # Assume 768-dim
        all_results = await self._vector_store.search(
            query_vector=dummy_vector,
            top_k=min(total, 10000),  # Cap at 10k for safety
        )

        for r in all_results:
            self._corpus.append(r.text)
            self._chunk_ids.append(r.chunk_id)
            self._metadata.append(r.metadata)

        # Tokenize and build BM25 index
        tokenized_corpus = [doc.lower().split() for doc in self._corpus]
        self._bm25 = BM25Okapi(tokenized_corpus)

        elapsed = time.perf_counter() - start
        logger.info(
            "BM25 index built | docs=%d | time=%.2fs",
            len(self._corpus),
            elapsed,
        )

    async def retrieve(self, query: Query, top_k: int) -> List[RetrievalResult]:
        """Run BM25 retrieval."""
        # Lazy index build
        if self._bm25 is None:
            await self._build_index()

        start = time.perf_counter()

        tokenized_query = query.text.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: List[RetrievalResult] = []
        for idx in top_indices:
            if scores[idx] == 0:
                continue  # Skip zero-score results

            results.append(RetrievalResult(
                chunk_id=self._chunk_ids[idx],
                text=self._corpus[idx],
                score=float(scores[idx]),
                metadata=self._metadata[idx],
                document_id=self._metadata[idx].get("document_id"),
            ))

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "BM25 retrieval complete | top_k=%d | results=%d | time=%.2fms",
            top_k,
            len(results),
            elapsed,
        )

        return results