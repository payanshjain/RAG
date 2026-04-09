"""
rag/generation/errors.py

Typed exception hierarchy for the generation layer.
"""


class GenerationError(RuntimeError):
    """Base exception for all generation failures."""


class ProviderError(GenerationError):
    """LLM provider (OpenAI, Anthropic, etc.) failed."""


class PromptTooLongError(GenerationError):
    """Assembled prompt exceeds model's context window."""


class HallucinationDetectedError(GenerationError):
    """Guardrails detected hallucinated content in response."""


class ToxicContentError(GenerationError):
    """Guardrails detected toxic content in response."""


class InvalidResponseError(GenerationError):
    """LLM returned malformed or empty response."""