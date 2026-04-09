"""
rag/generation/citations.py

Builds citations from retrieved chunks and adds them to answers.
"""

import logging
import re
from typing import List

from .config import CitationConfig
from .models import Citation

logger = logging.getLogger(__name__)


class CitationBuilder:
    """
    Adds inline citations to generated answers.
    Format: "Neural networks are... [1][2]"
    """

    def __init__(self, config: CitationConfig) -> None:
        self._config = config

    def build_citations(
        self,
        answer: str,
        contexts: List[dict],
    ) -> tuple[str, List[Citation]]:
        """
        Parse inline citation markers and build Citation objects.
        
        Args:
            answer: The raw answer text (may already have [1], [2] markers)
            contexts: List of dicts with 'chunk_id', 'text', 'metadata'
            
        Returns:
            (answer_with_sources_section, list_of_citations)
        """
        # Extract citation indices from answer
        cited_indices = set(re.findall(r'\[(\d+)\]', answer))
        
        # Build Citation objects
        citations: List[Citation] = []
        for idx_str in sorted(cited_indices, key=int):
            idx = int(idx_str)
            if idx < 1 or idx > len(contexts):
                logger.warning("Invalid citation index: %d (have %d contexts)", idx, len(contexts))
                continue
            
            ctx = contexts[idx - 1]  # 1-indexed to 0-indexed
            citation = Citation(
                index=idx,
                chunk_id=ctx.get("chunk_id", "unknown"),
                text=ctx.get("text", "")[:200],  # Excerpt (first 200 chars)
                metadata=ctx.get("metadata", {}),
                document_id=ctx.get("document_id"),
                source=self._format_source(ctx.get("metadata", {})),
            )
            citations.append(citation)

        # Add "Sources:" section if configured
        if self._config.include_sources_section and citations:
            sources_section = self._build_sources_section(citations)
            answer = f"{answer}\n\n{sources_section}"

        logger.debug("Citations built | count=%d", len(citations))
        return answer, citations

    @staticmethod
    def _format_source(metadata: dict) -> str:
        """Format metadata into a human-readable source string."""
        source = metadata.get("source", "Unknown")
        page = metadata.get("page")
        if page:
            return f"{source}, page {page}"
        return source

    @staticmethod
    def _build_sources_section(citations: List[Citation]) -> str:
        """Build the "Sources:" footer."""
        lines = ["Sources:"]
        for cit in citations:
            lines.append(f"[{cit.index}] {cit.source or 'Unknown source'}")
        return "\n".join(lines)
