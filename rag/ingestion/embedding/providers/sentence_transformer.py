import asyncio
import logging
from typing import List
from concurrent.futures import ThreadPoolExecutor

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Create a thread pool executor for CPU-bound tasks
_executor = ThreadPoolExecutor(max_workers=4)


class SentenceTransformerProvider:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        logger.info(f"Model loaded. Dimension: {self.dimension()}")

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a batch of texts.
        Runs in thread pool to not block async event loop.
        """
        if not texts:
            return []
        
        # Run in thread pool (sentence-transformers is CPU-bound)
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            _executor,
            self._encode_sync,
            texts
        )
        
        return embeddings
    
    def _encode_sync(self, texts: List[str]) -> List[List[float]]:
        """Synchronous encoding helper."""
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        # Convert numpy arrays to lists
        return [emb.tolist() for emb in embeddings]

    def dimension(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()


# Make it compatible with your existing EmbeddingService
class EmbeddingProvider:
    """Adapter to match your existing interface."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._provider = SentenceTransformerProvider(model_name)

    async def embed(self, texts: List[str]) -> List[List[float]]:
        return await self._provider.embed(texts)
    
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Match the interface your EmbeddingService expects."""
        return await self._provider.embed(texts)
    
    def get_dimension(self) -> int:
        return self._provider.dimension()