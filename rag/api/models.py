"""
rag/api/models.py

Pydantic models for API request/response contracts.
"""

from typing import List, Optional, Any, Dict
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl


# ============================================================
# /query endpoint
# ============================================================

class QueryRequest(BaseModel):
    """Request to query the RAG system."""
    query: str = Field(..., min_length=3, max_length=512, description="User's question")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of results to return")
    enable_streaming: Optional[bool] = Field(False, description="Enable streaming response")


class CitationResponse(BaseModel):
    """A single citation in the response."""
    index: int
    chunk_id: str
    text: str
    source: Optional[str] = None
    document_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Response from the query endpoint."""
    query_id: str
    response_id: str
    answer: str
    citations: List[CitationResponse]
    
    # Metadata
    model_used: str
    retrieval_strategy: str
    total_tokens: int
    cost_usd: float
    generation_time_ms: float
    retrieval_time_ms: float
    
    # Quality metrics (if available)
    hallucination_score: Optional[float] = None
    toxicity_score: Optional[float] = None


# ============================================================
# /ingest endpoint
# ============================================================

class IngestURLRequest(BaseModel):
    """Request to ingest content from a URL."""
    url: HttpUrl = Field(..., description="URL to fetch and ingest")
    metadata: Optional[dict] = Field(default_factory=dict, description="Additional metadata")


class IngestResponse(BaseModel):
    """Response from the ingest endpoint."""
    job_id: str
    status: str = "queued"
    message: str = "Ingestion job queued for processing"


# ============================================================
# /feedback endpoint
# ============================================================

class FeedbackRequest(BaseModel):
    """User feedback on a response."""
    query_id: UUID
    response_id: UUID
    feedback_type: str = Field(..., description="'thumbs_up' | 'thumbs_down'")
    comment: Optional[str] = Field(None, max_length=500)


class FeedbackResponse(BaseModel):
    """Confirmation of feedback submission."""
    status: str = "received"
    message: str = "Feedback recorded successfully"


# ============================================================
# /health endpoint
# ============================================================

class ServiceHealth(BaseModel):
    """Health status of a backend service."""
    name: str
    status: str  # "healthy" | "unhealthy"
    latency_ms: Optional[float] = None


class HealthResponse(BaseModel):
    """Overall system health."""
    status: str  # "healthy" | "degraded" | "unhealthy"
    services: List[ServiceHealth]


# ============================================================
# /metrics endpoint
# ============================================================

class MetricsResponse(BaseModel):
    """Improvement metrics."""
    total_queries: int
    total_evaluations: int
    mean_overall_score: float
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_relevance: float
    thumbs_up_rate: float

class IngestTextRequest(BaseModel):
    """Request model for ingesting text directly."""
    text: str
    metadata: Optional[Dict[str, Any]] = {}
    max_tokens: Optional[int] = 512
    overlap: Optional[int] = 50