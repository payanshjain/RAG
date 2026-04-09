import logging
import asyncio
from typing import List
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class HuggingFaceProvider:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info(f"Model loaded")

    def embed_sync(self, texts:List[str]) -> List[List[float]]:
        if not texts: return []
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return [emb.tolist() for emb in embeddings]

    def get_dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()
    
class EmbeddingProvider:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._provider = HuggingFaceProvider(model_name)
        self.model = self._provider.model

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return self._provider.embed_sync(texts)
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        return await asyncio.to_thread(self._provider.embed_sync, texts)
    
    def get_dimension(self) -> int:
        return self._provider.get_dimension()