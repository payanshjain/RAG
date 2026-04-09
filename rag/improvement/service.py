"""
rag/improvement/service.py

Main service that orchestrates the self-improvement loop.
"""

import logging
from typing import List
from uuid import UUID

from rag.retrieval.config import RetrievalConfig

from .config import ImprovementConfig
from .evaluation.evaluator import Evaluator
from .feedback.collector import FeedbackCollector
from .policy.storage import Storage
from .policy.updater import PolicyUpdater

logger = logging.getLogger(__name__)


class ImprovementService:
    """
    The self-improvement loop orchestrator.
    
    Call this after every query-response to record feedback and
    trigger evaluation + policy updates.
    """

    def __init__(
        self,
        storage: Storage,
        feedback_collector: FeedbackCollector,
        evaluator: Evaluator,
        policy_updater: PolicyUpdater,
        config: ImprovementConfig,
    ) -> None:
        self._storage = storage
        self._feedback = feedback_collector
        self._evaluator = evaluator
        self._policy_updater = policy_updater
        self._config = config

    async def process_response(
        self,
        query_id: UUID,
        response_id: UUID,
        query_text: str,
        answer_text: str,
        retrieved_contexts: List[str],
    ) -> None:
        """
        Process a query-response pair through the improvement loop.
        
        This is called AFTER the user gets their answer.
        It runs evaluation in the background.
        """
        # Queue evaluation (runs async)
        await self._evaluator.maybe_evaluate(
            query_id=query_id,
            response_id=response_id,
            query_text=query_text,
            answer_text=answer_text,
            retrieved_contexts=retrieved_contexts,
        )

    async def trigger_policy_update(
        self,
        current_config: RetrievalConfig,
    ) -> RetrievalConfig:
        """
        Manually trigger a policy update.
        
        Returns the updated config (or same if no update needed).
        """
        return await self._policy_updater.maybe_update(
            current_config=current_config,
            trigger_reason="manual",
        )

    async def get_metrics(self):
        """Get current improvement metrics."""
        return await self._storage.get_recent_metrics(limit=100)