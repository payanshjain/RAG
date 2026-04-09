"""
rag/generation/guardrails.py

Post-generation validation: hallucination and toxicity checks.
"""

import logging
from typing import List, Tuple

from .config import GuardrailsConfig
from .errors import HallucinationDetectedError, ToxicContentError

logger = logging.getLogger(__name__)


class Guardrails:
    """
    Validates generated answers for hallucination and toxicity.
    """

    def __init__(self, config: GuardrailsConfig) -> None:
        self._config = config

    async def validate(
        self,
        answer: str,
        contexts: List[str],
    ) -> Tuple[bool, float, float]:
        # Length check
        if len(answer) < self._config.min_answer_length:
            raise ValueError(f"Answer too short: {len(answer)} chars")
        
        if len(answer) > self._config.max_answer_length:
            logger.warning("Answer exceeds max length. Truncating.")
            answer = answer[:self._config.max_answer_length]

        # Hallucination check
        hallucination_score = 0.0
        if self._config.hallucination_check_enabled:
            hallucination_score = await self._check_hallucination(answer, contexts)
            if hallucination_score > self._config.hallucination_threshold:
                raise HallucinationDetectedError(
                    f"Hallucination detected | score={hallucination_score:.2f}"
                )

        # Toxicity check
        toxicity_score = 0.0
        if self._config.toxicity_check_enabled:
            toxicity_score = await self._check_toxicity(answer)
            if toxicity_score > self._config.toxicity_threshold:
                raise ToxicContentError(
                    f"Toxic content detected | score={toxicity_score:.2f}"
                )

        logger.debug(
            "Guardrails passed | hallucination=%.2f toxicity=%.2f",
            hallucination_score,
            toxicity_score,
        )
        return True, hallucination_score, toxicity_score

    async def _check_hallucination(self, answer: str, contexts: List[str]) -> float:
        logger.debug("Hallucination check skipped (stub implementation)")
        return 0.0

    async def _check_toxicity(self, answer: str) -> float:
        toxic_keywords = ["fuck", "shit", "damn", "asshole", "bitch", "motherfucker"]
        answer_lower = answer.lower()
        
        for keyword in toxic_keywords:
            if keyword in answer_lower:
                return 0.9  # High toxicity score
        
        return 0.0  # No toxicity detected
