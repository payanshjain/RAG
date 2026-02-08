# rag/embedding/providers/openai.py
from typing import List
from .base import EmbeddingProvider
from ..errors import ProviderRateLimitError, ProviderUnavailableError


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, client, model: str) -> None:
        self._client = client
        self._model = model

    async def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:  # FIX: guard against empty input
            return []

        try:
            response = await self._client.embeddings.create(
                model=self._model,
                input=texts,
            )
            return [item.embedding for item in response.data]

        except Exception as e:
            msg = str(e).lower()
            if "rate limit" in msg:
                raise ProviderRateLimitError(msg) from e
            raise ProviderUnavailableError(msg) from e  # FIX: chain original exception