from dataclasses import dataclass
from typing import Dict, List, Any
from uuid import UUID

@dataclass(frozen=True)
class Document:
    id: UUID
    text: str
    metadata: Dict[str, Any]

@dataclass(frozen=True)
class Chunk:
    id: UUID
    document_id: UUID
    text: str
    metadata: Dict[str, Any]

@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: Chunk
    embedding: List[float]
