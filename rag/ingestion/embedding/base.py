from abc import ABC, abstractmethod
from typing import List
from rag.ingestion.models import Chunk, EmbeddedChunk

class EmbeddingService(ABC):
    @abstractmethod
    async def embed_chunks(self, chunks: List[Chunk]) -> List[EmbeddedChunk]:
        """
        Converts chunks into embedded chunks.

        Guarantees:
        - Chunk ID preservation
        - Order stability
        - Partial failure isolation
        """
