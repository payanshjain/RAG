"""
rag/improvement/models.py

Pure data contracts for the self-improvement loop.
All models are frozen dataclasses.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID


class FeedbackType(Enum):
    """Type of feedback signal."""
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    DWELL_TIME = "dwell_time"
    COPY_ACTION = "copy_action"
    FOLLOWUP_QUERY = "followup_query"


class PolicyUpdateStrategy(Enum):
    """Strategy used to update retrieval policies."""
    MANUAL = "manual"
    GRADIENT_DESCENT = "gradient_descent"
    AB_TEST = "ab_test"


@dataclass(frozen=True)
class FeedbackSignal:
    """
    A single feedback signal collected from a user interaction.
    """
    query_id: UUID
    response_id: UUID
    feedback_type: FeedbackType
    value: float                    # e.g. dwell_time in seconds, or 1.0/-1.0 for thumbs
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass(frozen=True)
class EvaluationResult:
    """
    Auto-evaluation result for a single query-response pair.
    Uses RAGAS framework metrics.
    """
    query_id: UUID
    response_id: UUID
    
    # RAGAS metrics (all in [0, 1], higher = better)
    faithfulness: float             # Is answer grounded in retrieved chunks?
    answer_relevance: float         # Does answer address the query?
    context_relevance: float        # Were retrieved chunks relevant?
    context_precision: float        # Were top-ranked chunks most relevant?
    
    # Aggregated score
    overall_score: float            # Mean of the 4 metrics
    
    # Metadata
    evaluated_at: datetime = field(default_factory=datetime.utcnow)
    evaluator_model: str = "gpt-3.5-turbo"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyUpdate:
    """
    A record of a policy update that was applied.
    """
    update_id: UUID
    strategy: PolicyUpdateStrategy
    
    # What changed
    previous_config: Dict[str, Any]
    new_config: Dict[str, Any]
    delta: Dict[str, float]         # e.g. {"dense_weight": +0.05, "sparse_weight": -0.05}
    
    # Why it changed
    trigger_reason: str             # "manual", "scheduled", "batch_threshold_met"
    metrics_summary: Dict[str, float]  # Aggregate metrics that drove the decision
    
    # When
    applied_at: datetime = field(default_factory=datetime.utcnow)


@dataclass(frozen=True)
class ImprovementMetrics:
    """
    Summary metrics tracking improvement over time.
    """
    time_window_start: datetime
    time_window_end: datetime
    
    # Volume
    total_queries: int
    total_evaluations: int
    total_feedback_signals: int
    
    # Quality (mean scores over the window)
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_relevance: float
    mean_context_precision: float
    mean_overall_score: float
    
    # Feedback
    thumbs_up_count: int
    thumbs_down_count: int
    thumbs_up_rate: float           # thumbs_up / (thumbs_up + thumbs_down)
    
    # Delta vs previous window (if available)
    score_delta: Optional[float] = None