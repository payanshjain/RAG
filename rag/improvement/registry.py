"""
rag/improvement/registry.py

Factory to build the improvement service.
"""

import logging

from .config import ImprovementConfig
from .evaluation.evaluator import Evaluator
from .feedback.collector import FeedbackCollector
from .policy.storage import Storage
from .policy.updater import PolicyUpdater
from .service import ImprovementService

logger = logging.getLogger(__name__)


async def build_improvement_service(
    config: ImprovementConfig,
) -> ImprovementService:
    """
    Build a fully-configured ImprovementService.
    """
    logger.info("Building ImprovementService...")

    # Storage
    storage = Storage(config=config.storage)
    await storage.initialize()

    # Feedback collector
    feedback = FeedbackCollector(
        storage=storage,
        config=config.feedback,
    )

    # Evaluator
    evaluator = Evaluator(
        storage=storage,
        config=config.evaluator,
    )

    # Policy updater
    updater = PolicyUpdater(
        storage=storage,
        config=config.policy_update,
    )

    # Service
    service = ImprovementService(
        storage=storage,
        feedback_collector=feedback,
        evaluator=evaluator,
        policy_updater=updater,
        config=config,
    )

    logger.info("ImprovementService built successfully")
    return service