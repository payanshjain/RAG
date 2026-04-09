"""
rag/retrieval/query_processor.py

Query preprocessing and classification.

Responsibilities:
  - Clean and normalize query text
  - Classify query type (factoid, procedural, exploratory, etc.)
  - Validate query length
  
Query expansion (LLM-based rewriting) is NOT included in this version.
"""

import logging
import re
import unicodedata
from typing import Optional

from .config import QueryProcessorConfig
from .errors import QueryProcessingError
from .models import Query, QueryType

logger = logging.getLogger(__name__)


class QueryProcessor:
    """
    Processes raw user queries into normalized Query objects.
    """

    def __init__(self, config: QueryProcessorConfig) -> None:
        self._config = config

    def process(self, raw_query: str) -> Query:
        """
        Clean, normalize, and classify a raw query string.
        
        Args:
            raw_query: The user's input query as-is
            
        Returns:
            A Query object ready for retrieval
            
        Raises:
            QueryProcessingError: if the query is invalid (too short, too long, empty)
        """
        # Step 1: Basic cleaning
        cleaned = self._clean(raw_query)

        # Step 2: Validate length
        if len(cleaned) < self._config.min_query_length:
            raise QueryProcessingError(
                f"Query too short (min {self._config.min_query_length} chars): '{cleaned}'"
            )

        if len(cleaned) > self._config.max_query_length:
            logger.warning(
                "Query exceeds max length (%d). Truncating.",
                self._config.max_query_length,
            )
            cleaned = cleaned[:self._config.max_query_length]

        # Step 3: Classify query type
        query_type = self._classify(cleaned)

        logger.debug(
            "Query processed | type=%s | original='%s' | cleaned='%s'",
            query_type.value,
            raw_query[:50],
            cleaned[:50],
        )

        return Query(
            text=cleaned,
            query_type=query_type,
            original_text=raw_query,
        )

    def _clean(self, text: str) -> str:
        """
        Clean and normalize query text.
        
        Steps:
          - Strip leading/trailing whitespace
          - Normalize unicode (NFKC form)
          - Collapse multiple spaces to single space
          - Optionally lowercase (if configured)
        """
        # Strip
        text = text.strip()

        # Normalize unicode (e.g., "café" with combining accents → precomposed form)
        text = unicodedata.normalize("NFKC", text)

        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text)

        # Lowercase
        if self._config.lowercase:
            text = text.lower()

        return text

    def _classify(self, query: str) -> QueryType:
        """
        Classify query intent using simple heuristics.
        
        In production, you'd use a trained classifier here.
        For now, pattern matching is good enough.
        """
        query_lower = query.lower()

        # Factoid: starts with "what is", "who is", "when did"
        if re.match(r"^(what is|who is|when did|when was|where is)", query_lower):
            return QueryType.FACTOID

        # Definition: starts with "define", "explain"
        if re.match(r"^(define|explain|describe)", query_lower):
            return QueryType.DEFINITION

        # Comparison: contains "vs", "versus", "compare"
        if re.search(r"\b(vs|versus|compare|difference between)\b", query_lower):
            return QueryType.COMPARISON

        # Procedural: starts with "how to", "how do i", "how can i"
        if re.match(r"^(how to|how do i|how can i|how do you)", query_lower):
            return QueryType.PROCEDURAL

        # Exploratory: open-ended, no clear structure
        # Heuristic: short queries with no question words
        if len(query.split()) <= 3 and not re.search(r"\b(what|who|when|where|why|how)\b", query_lower):
            return QueryType.EXPLORATORY

        # Default: unknown
        return QueryType.UNKNOWN