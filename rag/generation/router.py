"""
rag/generation/router.py

Multi-model routing: decides which LLM to use for a query.
"""

import logging
from typing import Tuple, Union

from .config import OpenAIProviderConfig, GroqProviderConfig, RouterConfig

logger = logging.getLogger(__name__)


class ModelRouter:
    def __init__(
        self,
        provider_config: Union[OpenAIProviderConfig, GroqProviderConfig],
        router_config: RouterConfig,
    ) -> None:
        self._provider_config = provider_config
        self._router_config = router_config

    def route(
        self,
        query_type: str,
        num_contexts: int,
    ) -> Tuple[str, str]:
        """
        Decide which model to use.
        
        Args:
            query_type: The classified query type (factoid, comparison, etc.)
            num_contexts: How many chunks were retrieved
            
        Returns:
            (model_name, reason)
        """
        # Check if routing is disabled
        if not self._router_config.enabled:
            default_model = self._get_default_model()
            return default_model, "routing_disabled"

        # Check if provider has multiple models (OpenAI)
        has_multiple_models = hasattr(self._provider_config, 'model_smart')
        
        if not has_multiple_models:
            # Groq only has one model
            model = self._provider_config.model
            logger.info("Single model provider | model=%s", model)
            return model, "single_model_provider"

        # Multi-model routing (OpenAI)
        # Check query type
        if query_type in self._router_config.use_smart_for_query_types:
            logger.info("Routing to smart model | reason=query_type:%s", query_type)
            return self._provider_config.model_smart, f"query_type:{query_type}"

        # Check number of contexts
        if num_contexts > self._router_config.use_smart_if_contexts_gt:
            logger.info("Routing to smart model | reason=contexts:%d", num_contexts)
            return self._provider_config.model_smart, f"contexts:{num_contexts}"

        # Default: fast model
        logger.info("Routing to fast model | query_type=%s contexts=%d", query_type, num_contexts)
        return self._provider_config.model_fast, "default"

    def _get_default_model(self) -> str:
        """Get the default model from config."""
        # Try 'model' first (Groq), then 'model_fast' (OpenAI)
        if hasattr(self._provider_config, 'model'):
            return self._provider_config.model
        elif hasattr(self._provider_config, 'model_fast'):
            return self._provider_config.model_fast
        else:
            return "llama-3.1-8b-instant"  # Safe fallback

            