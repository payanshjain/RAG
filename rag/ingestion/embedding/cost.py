# rag/embedding/cost.py
from dataclasses import dataclass

@dataclass
class EmbeddingCost:
    tokens: int
    usd: float

class CostTracker:
    def __init__(self, cost_per_1k_tokens: float) -> None:
        self._cost_per_1k_tokens = cost_per_1k_tokens
        self._total_tokens = 0
        self._total_cost = 0.0

    def record(self, tokens: int) -> None:
        cost = (tokens / 1000.0) * self._cost_per_1k_tokens
        self._total_tokens += tokens
        self._total_cost += cost

    def snapshot(self) -> EmbeddingCost:
        return EmbeddingCost(
            tokens=self._total_tokens,
            usd=round(self._total_cost, 6),
        )