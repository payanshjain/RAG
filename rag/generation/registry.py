"""
rag/generation/registry.py

Factory to build the generation service.
"""

import logging

from .citations import CitationBuilder
from .config import GenerationConfig
from .guardrails import Guardrails
from .prompts.template import PromptTemplate
from .providers.openai import OpenAIProvider
from .providers.groq import GroqProvider  # NEW IMPORT
from .router import ModelRouter
from .service import GenerationService

logger = logging.getLogger(__name__)


def build_generation_service(config: GenerationConfig) -> GenerationService:
    """
    Build a fully-configured GenerationService.
    Now supports both OpenAI and Groq.
    """
    logger.info("Building GenerationService | provider=%s", config.provider)

    # Build provider based on config
    if config.provider == "openai":
        if config.openai is None:
            raise ValueError("OpenAI config required when provider='openai'")
        provider = OpenAIProvider(config=config.openai)
        provider_config = config.openai
    
    elif config.provider == "groq":  # NEW
        if config.groq is None:
            raise ValueError("Groq config required when provider='groq'")
        provider = GroqProvider(
            api_key=config.groq.api_key,
            model=config.groq.model,
        )
        provider_config = config.groq
    
    else:
        raise ValueError(f"Unknown provider: {config.provider}")

    # Build components
    prompt_template = PromptTemplate(config=config.prompts)
    
    router = ModelRouter(
        provider_config=provider_config,  # Works with both OpenAI and Groq configs
        router_config=config.router,
    )
    
    guardrails = Guardrails(config=config.guardrails)
    citation_builder = CitationBuilder(config=config.citations)

    # Assemble service
    service = GenerationService(
        provider=provider,
        prompt_template=prompt_template,
        router=router,
        guardrails=guardrails,
        citation_builder=citation_builder,
        config=config,
    )

    logger.info("GenerationService built successfully")
    return service