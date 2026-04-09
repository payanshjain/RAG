"""
rag/generation/prompts/template.py

Prompt template engine using Jinja2.
"""

import logging
from typing import Dict, List

from jinja2 import Template

from ..config import PromptConfig
from ..errors import PromptTooLongError

logger = logging.getLogger(__name__)


class PromptTemplate:
    def __init__(self, config: PromptConfig) -> None:
        self._config = config
        
        # Base template (generic)
        self._base_template = Template("""
{{ system_instruction }}

Context:
{% for ctx in contexts %}
[{{ loop.index }}] {{ ctx.text }}
{% if ctx.metadata and include_metadata %}
   (Source: {{ ctx.metadata.get('source', 'Unknown') }})
{% endif %}

{% endfor %}

Question: {{ query }}

Answer (cite sources using [1], [2], etc.):
""".strip())

    def assemble(
        self,
        query: str,
        contexts: List[Dict],
        query_type: str = "unknown",
    ) -> str:
        """
        Assemble a prompt from query + retrieved contexts.
        
        Args:
            query: The user's question
            contexts: List of dicts with 'text' and 'metadata' keys
            query_type: Query type hint (factoid, procedural, etc.)
        
        Returns:
            The assembled prompt string
            
        Raises:
            PromptTooLongError: if assembled prompt exceeds max_context_length
        """
        # Truncate contexts if needed
        truncated_contexts = self._truncate_contexts(contexts)
        # Guard: no context retrieved → don't hallucinate
        if not truncated_contexts:
            logger.warning("No contexts retrieved — returning fallback answer")
            return f"{self._config.system_instruction}\n\nQuestion: {query}\n\nAnswer: I could not find relevant information in the knowledge base to answer this question. Please make sure relevant documents have been ingested."
        
        # Render template
        prompt = self._base_template.render(
            system_instruction=self._config.system_instruction,
            contexts=truncated_contexts,
            query=query,
            include_metadata=self._config.include_metadata,
        )
        
        # Validate length
        if len(prompt) > self._config.max_context_length:
            raise PromptTooLongError(
                f"Prompt length {len(prompt)} exceeds max {self._config.max_context_length}"
            )
        
        logger.debug("Prompt assembled | length=%d contexts=%d", len(prompt), len(contexts))
        return prompt

    def _truncate_contexts(self, contexts: List[Dict]) -> List[Dict]:
        truncated = []
        total_length = 0
        max_len = self._config.max_context_length
        
        for ctx in contexts:
            ctx_len = len(ctx["text"]) + 50  # +50 for template overhead
            if total_length + ctx_len > max_len:
                logger.warning(
                    "Truncating contexts | kept=%d dropped=%d",
                    len(truncated),
                    len(contexts) - len(truncated),
                )
                break
            truncated.append(ctx)
            total_length += ctx_len
        
        return truncated
    