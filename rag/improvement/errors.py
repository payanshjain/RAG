"""
rag/improvement/errors.py

Typed exception hierarchy for the self-improvement loop.
"""


class ImprovementError(RuntimeError):
    """Base exception for all improvement loop failures."""


class FeedbackCollectionError(ImprovementError):
    """Failed to collect or store feedback signals."""


class EvaluationError(ImprovementError):
    """Evaluation (RAGAS) failed."""


class PolicyUpdateError(ImprovementError):
    """Policy update logic failed."""


class StorageError(ImprovementError):
    """Persistence backend (SQLite) failed."""


class InsufficientDataError(ImprovementError):
    """Not enough evaluated queries to trigger a policy update."""