"""
rag/generation/config.py

All configuration for the generation layer.
Updated to support both OpenAI and Groq providers.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class OpenAIProviderConfig:
    """Config for OpenAI LLM provider."""
    api_key: str
    model_fast: str = "gpt-3.5-turbo"
    model_smart: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 1000
    timeout: int = 30


@dataclass(frozen=True)
class GroqProviderConfig:
    """Config for Groq LLM provider (FREE)."""
    api_key: str
    model: str = "llama-3.1-8b-instant"
    temperature: float = 0.1
    max_tokens: int = 1000
    timeout: int = 60


@dataclass(frozen=True)
class AnthropicProviderConfig:
    """Config for Anthropic (Claude) provider."""
    api_key: str
    model: str = "claude-3-5-sonnet-20241022"
    temperature: float = 0.1
    max_tokens: int = 1000
    timeout: int = 30


@dataclass(frozen=True)
class PromptConfig:
    """Config for prompt templates."""
    max_context_length: int = 8000
    include_metadata: bool = True
    system_instruction: str = (
        "You are a helpful AI assistant. Answer the user's question "
        "based ONLY on the provided context. If the answer is not in "
        "the context, say so. Be concise and accurate."
    )


@dataclass(frozen=True)
class GuardrailsConfig:
    """Config for post-generation validation."""
    hallucination_check_enabled: bool = False
    hallucination_threshold: float = 0.7
    toxicity_check_enabled: bool = True
    toxicity_threshold: float = 0.8
    min_answer_length: int = 10
    max_answer_length: int = 5000


@dataclass(frozen=True)
class CitationConfig:
    """Config for citation generation."""
    format: str = "inline_numbers"
    include_sources_section: bool = True


@dataclass(frozen=True)
class RouterConfig:
    """Config for multi-model routing."""
    enabled: bool = True
    use_smart_for_query_types: list = None
    use_smart_if_contexts_gt: int = 5
    
    def __post_init__(self):
        if self.use_smart_for_query_types is None:
            object.__setattr__(
                self, 
                'use_smart_for_query_types', 
                ["comparison", "exploratory"]
            )


@dataclass(frozen=True)
class GenerationConfig:
    """Top-level generation config."""
    provider: str = "groq"  # "openai" | "groq" | "anthropic"
    streaming_enabled: bool = False
    
    # Provider configs
    openai: Optional[OpenAIProviderConfig] = None
    groq: Optional[GroqProviderConfig] = None
    anthropic: Optional[AnthropicProviderConfig] = None
    
    # Component configs
    prompts: PromptConfig = PromptConfig()
    guardrails: GuardrailsConfig = GuardrailsConfig()
    citations: CitationConfig = CitationConfig()
    router: RouterConfig = RouterConfig()