"""
rag/generation/models.py

Pure data contracts for the generation layer.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID


@dataclass(frozen=True)
class Citation:
    """
    A single source citation.
    Links answer text back to a retrieved chunk.
    """
    index: int                      # Citation number [1], [2], etc.
    chunk_id: str
    text: str                       # Excerpt from the chunk
    metadata: Dict[str, Any] = field(default_factory=dict)
    document_id: Optional[str] = None
    source: Optional[str] = None    # e.g. "report.pdf, page 5"


@dataclass(frozen=True)
class GenerationRequest:
    """
    Request to generate an answer.
    """
    query_id: UUID
    query_text: str
    retrieved_contexts: List[str]   # List of chunk texts
    retrieval_metadata: List[Dict[str, Any]] = field(default_factory=list)
    query_type: Optional[str] = None  # "factoid", "procedural", etc.


@dataclass(frozen=True)
class GenerationResponse:
    """
    The final generated answer with citations and metadata.
    """
    response_id: UUID
    query_id: UUID
    
    # The answer
    answer: str
    
    # Citations
    citations: List[Citation]
    
    # Metadata
    model_used: str                 # e.g. "gpt-4", "gpt-3.5-turbo"
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    
    # Guardrails results
    hallucination_score: Optional[float] = None  # 0-1, higher = more likely hallucinated
    toxicity_score: Optional[float] = None       # 0-1, higher = more toxic
    guardrails_passed: bool = True
    
    # Timing
    generation_time_ms: float = 0.0
