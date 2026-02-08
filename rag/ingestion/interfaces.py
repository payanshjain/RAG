from abc import ABC, abstractmethod
from typing import AsyncIterable, List
from .models import Document, Chunk, EmbeddedChunk


class DocumentLoader(ABC):
    @abstractmethod
    async def load(self) -> AsyncIterable[Document]:
        """Load raw documents from a source."""


class Chunker(ABC):
    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """Split a document into semantically meaningful chunks."""


class Embedder(ABC):
    @abstractmethod
    async def embed(self, chunks: List[Chunk]) -> List[EmbeddedChunk]:
        """Generate embeddings for chunks."""


class VectorIndexWriter(ABC):
    @abstractmethod
    async def write(self, items: List[EmbeddedChunk]) -> None:
        """Persist embedded chunks into a vector index."""