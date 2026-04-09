import os
from typing import List
from openai import AsyncOpenAI

class OpenAIEmbeddingProvider:
    def __init__(self, model_name: str = "text-embedding-3-small"):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model_name = model_name
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed texts using OpenAI API."""
        if not texts:
            return []
        
        response = await self.client.embeddings.create(
            input=texts,
            model=self.model_name
        )
        
        return [item.embedding for item in response.data]
    
    def get_dimension(self) -> int:
        # text-embedding-3-small is 1536 dimensions
        return 1536


class EmbeddingProvider:
    """Adapter for OpenAI."""
    
    def __init__(self, model_name: str = "text-embedding-3-small"):
        self._provider = OpenAIEmbeddingProvider(model_name)
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        return await self._provider.embed(texts)
    
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return await self.embed(texts)
    
    def get_dimension(self) -> int:
        return self._provider.get_dimension()