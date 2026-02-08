# rag/embedding/batching.py
from typing import Iterable, List, TypeVar

T = TypeVar("T")

def batch(items: Iterable[T], size: int) -> List[List[T]]:
    if size <= 0:
        raise ValueError("batch size must be positive")

    items = list(items)
    return [items[i:i + size] for i in range(0, len(items), size)]
