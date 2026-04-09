"""
rag/improvement/policy/updater.py

Policy updater: analyzes metrics and updates retrieval configuration.
"""

import logging
from typing import Dict
from uuid import uuid4

from rag.retrieval.config import RetrievalConfig

from ..config import PolicyUpdateConfig
from ..errors import InsufficientDataError, PolicyUpdateError
from ..models import ImprovementMetrics, PolicyUpdate, PolicyUpdateStrategy
from .storage import Storage

logger = logging.getLogger(__name__)


class PolicyUpdater:
    """
    The brain of the self-improvement loop.
    Decides when and how to update retrieval policies.
    """

    def __init__(
        self,
        storage: Storage,
        config: PolicyUpdateConfig,
    ) -> None:
        self._storage = storage
        self._config = config

    async def maybe_update(
        self,
        current_config: RetrievalConfig,
        trigger_reason: str = "manual",
    ) -> RetrievalConfig:
        """
        Maybe update the retrieval config based on accumulated metrics.
        
        Args:
            current_config: The current retrieval configuration
            trigger_reason: Why this update was triggered
            
        Returns:
            Updated config (or same config if no update needed)
        """
        # Check if we have enough data
        eval_count = await self._storage.get_unevaluated_count()
        
        if eval_count < self._config.min_evaluations_for_update:
            logger.info(
                "Insufficient data for policy update | have=%d need=%d",
                eval_count,
                self._config.min_evaluations_for_update,
            )
            raise InsufficientDataError(
                f"Need at least {self._config.min_evaluations_for_update} evaluations, have {eval_count}"
            )

        # Get recent metrics
        metrics = await self._storage.get_recent_metrics(limit=eval_count)

        # Decide if we should update
        if not self._should_update(metrics):
            logger.info("Metrics look good. No policy update needed.")
            return current_config

        # Apply update strategy
        if self._config.default_strategy == "gradient_descent":
            new_config = self._gradient_descent_update(current_config, metrics)
        else:
            # Manual or A/B test — not implemented yet
            logger.warning("Strategy %s not implemented. No update.", self._config.default_strategy)
            return current_config

        # Record the update
        delta = self._compute_delta(current_config, new_config)
        update = PolicyUpdate(
            update_id=uuid4(),
            strategy=PolicyUpdateStrategy.GRADIENT_DESCENT,
            previous_config=self._config_to_dict(current_config),
            new_config=self._config_to_dict(new_config),
            delta=delta,
            trigger_reason=trigger_reason,
            metrics_summary={
                "mean_overall_score": metrics.mean_overall_score,
                "thumbs_up_rate": metrics.thumbs_up_rate,
            },
        )
        await self._storage.store_policy_update(update)

        logger.info(
            "Policy updated | strategy=%s delta=%s",
            self._config.default_strategy,
            delta,
        )
        return new_config

    def _should_update(self, metrics: ImprovementMetrics) -> bool:
        """Decide if metrics indicate we should update."""
        # Simple heuristic: if overall score is low, update
        if metrics.mean_overall_score < 0.7:
            return True
        # Or if thumbs down rate is high
        if metrics.thumbs_up_rate < 0.5:
            return True
        return False

    def _gradient_descent_update(
        self,
        current_config: RetrievalConfig,
        metrics: ImprovementMetrics,
    ) -> RetrievalConfig:
        """
        Update config using gradient descent.
        
        Simple heuristic:
        - If context_relevance is low → increase sparse weight (keywords matter)
        - If faithfulness is low → increase reranking
        """
        new_hybrid_config = current_config.hybrid
        
        # Adjust weights
        if metrics.mean_context_relevance < 0.7:
            # Boost sparse (keyword) retrieval
            new_dense_weight = max(0.5, current_config.hybrid.dense_weight - self._config.learning_rate)
            new_sparse_weight = 1.0 - new_dense_weight
            
            from rag.retrieval.config import HybridRetrieverConfig
            new_hybrid_config = HybridRetrieverConfig(
                top_k=current_config.hybrid.top_k,
                rrf_k=current_config.hybrid.rrf_k,
                dense_weight=new_dense_weight,
                sparse_weight=new_sparse_weight,
            )

        # Return updated config
        from dataclasses import replace
        return replace(current_config, hybrid=new_hybrid_config)

    def _compute_delta(
        self,
        old: RetrievalConfig,
        new: RetrievalConfig,
    ) -> Dict[str, float]:
        """Compute the change between configs."""
        return {
            "dense_weight": new.hybrid.dense_weight - old.hybrid.dense_weight,
            "sparse_weight": new.hybrid.sparse_weight - old.hybrid.sparse_weight,
        }

    @staticmethod
    def _config_to_dict(config: RetrievalConfig) -> Dict:
        """Serialize config to dict for storage."""
        return {
            "default_strategy": config.default_strategy,
            "use_reranking": config.use_reranking,
            "hybrid_dense_weight": config.hybrid.dense_weight,
            "hybrid_sparse_weight": config.hybrid.sparse_weight,
        }