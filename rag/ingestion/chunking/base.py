# rag/ingestion/chunking/base.py
from abc import ABC, abstractmethod
from typing import List
from ..models import Document, Chunk


class Chunker(ABC):
    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """Split a document into semantically meaningful chunks."""