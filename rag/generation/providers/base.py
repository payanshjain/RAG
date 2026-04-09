"""
rag/generation/providers/base.py

Abstract LLM provider interface.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict


class LLMProvider(ABC):
    """
    Base interface for LLM providers.
    
    All providers (OpenAI, Anthropic, etc.) implement this.
    """

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict:
        """
        Generate a completion (non-streaming).
        
        Args:
            prompt: The assembled prompt
            model: Model identifier (e.g. "gpt-4")
            temperature: Sampling temperature
            max_tokens: Max tokens to generate
            
        Returns:
            Dict with keys:
              - text: str (the generated text)
              - prompt_tokens: int
              - completion_tokens: int
              - total_tokens: int
        """

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """
        Generate a completion with streaming.
        
        Yields tokens as they arrive from the LLM.
        """
