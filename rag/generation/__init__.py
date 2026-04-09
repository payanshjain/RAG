"""
rag/generation/

Generation layer for the RAG system.
"""

from .citations import CitationBuilder
from .config import (
    AnthropicProviderConfig,
    CitationConfig,
    GenerationConfig,
    GuardrailsConfig,
    OpenAIProviderConfig,
    PromptConfig,
    RouterConfig,
)
from .errors import (
    GenerationError,
    HallucinationDetectedError,
    InvalidResponseError,
    PromptTooLongError,
    ProviderError,
    ToxicContentError,
)
from .guardrails import Guardrails
from .models import Citation, GenerationRequest, GenerationResponse
from .prompts.template import PromptTemplate
from .providers.base import LLMProvider
from .providers.openai import OpenAIProvider
from .registry import build_generation_service
from .router import ModelRouter
from .service import GenerationService

__all__ = [
    # Core
    "GenerationService",
    "build_generation_service",
    # Components
    "LLMProvider",
    "OpenAIProvider",
    "PromptTemplate",
    "ModelRouter",
    "Guardrails",
    "CitationBuilder",
    # Models
    "GenerationRequest",
    "GenerationResponse",
    "Citation",
    # Config
    "GenerationConfig",
    "OpenAIProviderConfig",
    "AnthropicProviderConfig",
    "PromptConfig",
    "GuardrailsConfig",
    "CitationConfig",
    "RouterConfig",
    # Errors
    "GenerationError",
    "ProviderError",
    "PromptTooLongError",
    "HallucinationDetectedError",
    "ToxicContentError",
    "InvalidResponseError",
]