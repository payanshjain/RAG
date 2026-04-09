import logging
from typing import AsyncIterator, Dict

import httpx

from ..errors import ProviderError
from .base import LLMProvider

logger = logging.getLogger(__name__)


class GroqProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://api.groq.com/openai/v1"
        
        self.client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=60.0, 
        )
        
        logger.info(f"GroqProvider initialized with model: {model}")

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict:
        """
        Generate completion using Groq API.
        Groq is OpenAI-compatible, so same interface.
        """
        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": model or self.model,  # Use default if not specified
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            
            response.raise_for_status()
            data = response.json()
            
            return {
                "text": data["choices"][0]["message"]["content"],
                "prompt_tokens": data["usage"]["prompt_tokens"],
                "completion_tokens": data["usage"]["completion_tokens"],
                "total_tokens": data["usage"]["total_tokens"],
            }
        
        except httpx.HTTPStatusError as e:
            logger.error(f"Groq API error: {e.response.text}")
            raise ProviderError(f"Groq API failed: {e}") from e
        
        except Exception as e:
            raise ProviderError(f"Groq generation failed: {e}") from e

    async def generate_stream(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """
        Streaming not implemented for simplicity.
        Groq supports it, but not needed for MVP.
        """
        raise NotImplementedError("Streaming not implemented with Groq provider")
    
    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()