"""
rag/improvement/config.py

All configuration for the self-improvement loop.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FeedbackCollectorConfig:
    """Config for feedback collection."""
    enabled: bool = True
    store_anonymous: bool = True    # Store signals even if user is anonymous


@dataclass(frozen=True)
class EvaluatorConfig:
    """Config for RAGAS evaluation."""
    enabled: bool = True
    sampling_rate: float = 0.15     # Evaluate 15% of responses
    evaluator_model: str = "gpt-3.5-turbo"  # LLM used as judge
    api_key: Optional[str] = None   # OpenAI API key (load from env)
    batch_size: int = 10            # How many to evaluate in parallel


@dataclass(frozen=True)
class PolicyUpdateConfig:
    """Config for policy updates."""
    # Manual/batch trigger
    manual_enabled: bool = True
    min_evaluations_for_update: int = 100   # Require at least 100 evals before update
    
    # Scheduled trigger
    scheduled_enabled: bool = True
    schedule_cron: str = "0 2 * * *"        # Daily at 2 AM UTC (cron syntax)
    
    # Update strategy
    default_strategy: str = "gradient_descent"  # "manual" | "gradient_descent" | "ab_test"
    
    # Gradient descent params (if using that strategy)
    learning_rate: float = 0.01
    min_score_delta: float = 0.02   # Only update if improvement >= 2%
    
    # A/B test params (if using that strategy)
    ab_test_duration_hours: int = 24
    ab_test_min_samples_per_variant: int = 50


@dataclass(frozen=True)
class StorageConfig:
    """Config for persistence backend."""
    backend: str = "sqlite"         # "sqlite" | "postgresql" | "json"
    sqlite_path: str = "./rag_improvement.db"
    postgres_url: Optional[str] = None


@dataclass(frozen=True)
class ImprovementConfig:
    """Top-level config for the self-improvement loop."""
    feedback: FeedbackCollectorConfig = FeedbackCollectorConfig()
    evaluator: EvaluatorConfig = EvaluatorConfig()
    policy_update: PolicyUpdateConfig = PolicyUpdateConfig()
    storage: StorageConfig = StorageConfig()