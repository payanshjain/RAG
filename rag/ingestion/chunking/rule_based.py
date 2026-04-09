# rag/ingestion/chunking/rule_based.py
from typing import List
from uuid import uuid4
from ..models import Document, Chunk
from .base import Chunker


class RuleBasedChunker(Chunker):
    def __init__(self, max_tokens: int, overlap: int) -> None:
        if overlap >= max_tokens:
            raise ValueError("overlap must be < max_tokens")
        self._max_tokens = max_tokens
        self._overlap = overlap

    def chunk(self, document: Document) -> List[Chunk]:
        words = document.text.split()
        chunks: List[Chunk] = []

        start = 0
        while start < len(words):
            end = min(start + self._max_tokens, len(words))  # FIX: clamp to actual length
            chunk_words = words[start:end]

            chunks.append(
                Chunk(
                    id=uuid4(),
                    document_id=document.id,
                    text=" ".join(chunk_words),
                    metadata={
                        **document.metadata,
                        "chunk_start": start,
                        "chunk_end": end,  # now accurate
                    },
                )
            )

            next_start = end - self._overlap
            if next_start <= start:
                break
            start = next_start

        return chunks
    