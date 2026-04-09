"""
rag/improvement/

Self-improvement loop for the RAG system.
"""

from .config import (
    EvaluatorConfig,
    FeedbackCollectorConfig,
    ImprovementConfig,
    PolicyUpdateConfig,
    StorageConfig,
)
from .errors import (
    EvaluationError,
    FeedbackCollectionError,
    ImprovementError,
    InsufficientDataError,
    PolicyUpdateError,
    StorageError,
)
from .evaluation.evaluator import Evaluator
from .feedback.collector import FeedbackCollector
from .models import (
    EvaluationResult,
    FeedbackSignal,
    FeedbackType,
    ImprovementMetrics,
    PolicyUpdate,
    PolicyUpdateStrategy,
)
from .policy.storage import Storage
from .policy.updater import PolicyUpdater
from .registry import build_improvement_service
from .service import ImprovementService

__all__ = [
    # Core
    "ImprovementService",
    "build_improvement_service",
    # Components
    "FeedbackCollector",
    "Evaluator",
    "PolicyUpdater",
    "Storage",
    # Models
    "FeedbackSignal",
    "FeedbackType",
    "EvaluationResult",
    "PolicyUpdate",
    "PolicyUpdateStrategy",
    "ImprovementMetrics",
    # Config
    "ImprovementConfig",
    "FeedbackCollectorConfig",
    "EvaluatorConfig",
    "PolicyUpdateConfig",
    "StorageConfig",
    # Errors
    "ImprovementError",
    "FeedbackCollectionError",
    "EvaluationError",
    "PolicyUpdateError",
    "StorageError",
    "InsufficientDataError",
]