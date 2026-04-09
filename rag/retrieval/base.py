"""
rag/retrieval/base.py

Abstract interfaces for retrievers and rerankers.
All concrete implementations must inherit from these.
"""

from abc import ABC, abstractmethod
from typing import List

from .models import Query, RetrievalResult


class Retriever(ABC):
    """
    Base interface for all retrieval strategies.
    
    Dense, sparse, and hybrid retrievers all implement this.
    """

    @abstractmethod
    async def retrieve(self, query: Query, top_k: int) -> List[RetrievalResult]:
        """
        Retrieve the top-k most relevant chunks for a query.
        
        Args:
            query: The processed query
            top_k: How many results to return
            
        Returns:
            List of RetrievalResult, ordered by descending score
        """


class Reranker(ABC):
    """
    Base interface for rerankers.
    
    Takes an initial retrieval result set and re-scores it using
    a more expensive model.
    """

    @abstractmethod
    async def rerank(
        self,
        query: Query,
        results: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        Rerank a set of retrieval results.
        
        Args:
            query: The query these results were retrieved for
            results: Initial retrieval results (pre-reranking)
            top_k: How many to return after reranking
            
        Returns:
            Reranked results, ordered by descending rerank_score
        """