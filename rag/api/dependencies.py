"""
rag/api/dependencies.py

Dependency injection for FastAPI endpoints.
Provides access to services (retrieval, generation, improvement).
"""

import logging
from typing import Optional

from fastapi import Depends, Header

from rag.generation import GenerationService
from rag.improvement import ImprovementService
from rag.retrieval import RetrievalService

from .config import APIConfig
from .errors import AuthenticationError

logger = logging.getLogger(__name__)


# ============================================================
# Global service instances (initialized at startup)
# ============================================================

_retrieval_service: Optional[RetrievalService] = None
_generation_service: Optional[GenerationService] = None
_improvement_service: Optional[ImprovementService] = None
_api_config: Optional[APIConfig] = None


def initialize_services(
    retrieval: RetrievalService,
    generation: GenerationService,
    improvement: ImprovementService,
    config: APIConfig,
) -> None:
    """
    Initialize global service instances.
    Called once at app startup.
    """
    global _retrieval_service, _generation_service, _improvement_service, _api_config
    _retrieval_service = retrieval
    _generation_service = generation
    _improvement_service = improvement
    _api_config = config
    logger.info("Services initialized for dependency injection")


# ============================================================
# Dependencies
# ============================================================

async def get_api_config() -> APIConfig:
    """Get the API configuration."""
    if _api_config is None:
        raise RuntimeError("API config not initialized. Call initialize_services() first.")
    return _api_config


async def verify_api_key(
    x_api_key: Optional[str] = Header(None),
    config: APIConfig = Depends(get_api_config),
) -> None:
    """
    Verify API key if authentication is enabled.
    
    Raises:
        AuthenticationError: if auth is enabled and key is invalid
    """
    if not config.auth_enabled:
        return  # Auth disabled, allow through
    
    if x_api_key is None:
        raise AuthenticationError("Missing API key. Provide X-API-Key header.")
    
    if x_api_key != config.api_key:
        raise AuthenticationError("Invalid API key")


async def get_retrieval_service() -> RetrievalService:
    """Get the retrieval service."""
    if _retrieval_service is None:
        raise RuntimeError("Retrieval service not initialized")
    return _retrieval_service


async def get_generation_service() -> GenerationService:
    """Get the generation service."""
    if _generation_service is None:
        raise RuntimeError("Generation service not initialized")
    return _generation_service


async def get_improvement_service() -> ImprovementService:
    """Get the improvement service."""
    if _improvement_service is None:
        raise RuntimeError("Improvement service not initialized")
    return _improvement_service
