import logging
import time
from typing import List
from uuid import uuid4

from .citations import CitationBuilder
from .config import GenerationConfig
from .errors import GenerationError
from .guardrails import Guardrails
from .models import GenerationRequest, GenerationResponse
from .prompts.template import PromptTemplate
from .providers.base import LLMProvider
from .router import ModelRouter

logger = logging.getLogger(__name__)


class GenerationService:
    def __init__(
        self,
        provider: LLMProvider,
        prompt_template: PromptTemplate,
        router: ModelRouter,
        guardrails: Guardrails,
        citation_builder: CitationBuilder,
        config: GenerationConfig,
    ) -> None:
        self._provider = provider
        self._prompt_template = prompt_template
        self._router = router
        self._guardrails = guardrails
        self._citation_builder = citation_builder
        self._config = config

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """
        Generate an answer for a query.
        
        Pipeline:
          1. Assemble prompt from template + contexts
          2. Route to appropriate model (fast vs smart)
          3. Call LLM provider
          4. Run guardrails
          5. Build citations
          6. Return response
        """
        start = time.perf_counter()

        # Step 1: Assemble prompt
        contexts_dicts = [
            {
                "text": text,
                "metadata": meta,
                "chunk_id": meta.get("chunk_id", ""),
                "document_id": meta.get("document_id", ""),
            }
            for text, meta in zip(request.retrieved_contexts, request.retrieval_metadata)
        ]
        
        prompt = self._prompt_template.assemble(
            query=request.query_text,
            contexts=contexts_dicts,
            query_type=request.query_type or "unknown",
        )

        # Step 2: Route to model
        model, route_reason = self._router.route(
            query_type=request.query_type or "unknown",
            num_contexts=len(request.retrieved_contexts),
        )
        logger.info("Model selected | model=%s reason=%s", model, route_reason)

        # Step 3: Generate
        try:
            result = await self._provider.generate(
                prompt=prompt,
                model=model,
                temperature=self._config.groq.temperature,
                max_tokens=self._config.groq.max_tokens,
            )
            answer = result["text"]
            prompt_tokens = result["prompt_tokens"]
            completion_tokens = result["completion_tokens"]
            total_tokens = result["total_tokens"]
        
        except Exception as exc:
            raise GenerationError("LLM generation failed") from exc

        # Step 4: Guardrails
        guardrails_passed = True
        hallucination_score = None
        toxicity_score = None
        
        try:
            passed, h_score, t_score = await self._guardrails.validate(
                answer=answer,
                contexts=request.retrieved_contexts,
            )
            guardrails_passed = passed
            hallucination_score = h_score
            toxicity_score = t_score
        except Exception as exc:
            logger.error("Guardrails failed: %s", exc)
            guardrails_passed = False

        # Step 5: Build citations
        answer_with_sources, citations = self._citation_builder.build_citations(
            answer=answer,
            contexts=contexts_dicts,
        )

        # Step 6: Compute cost (rough estimate)
        cost_usd = self._estimate_cost(model, total_tokens)

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "Generation complete | model=%s tokens=%d cost=$%.4f time=%.2fms",
            model,
            total_tokens,
            cost_usd,
            elapsed,
        )

        return GenerationResponse(
            response_id=uuid4(),
            query_id=request.query_id,
            answer=answer_with_sources,
            citations=citations,
            model_used=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            hallucination_score=hallucination_score,
            toxicity_score=toxicity_score,
            guardrails_passed=guardrails_passed,
            generation_time_ms=elapsed,
        )

    @staticmethod
    def _estimate_cost(model: str, total_tokens: int) -> float:
        """
        Rough cost estimation based on OpenAI pricing (as of 2024).
        """
        # Prices per 1k tokens (prompt + completion combined, rough average)
        prices = {
            "gpt-4": 0.06,
            "gpt-4o": 0.015,
            "gpt-3.5-turbo": 0.002,
        }
        price_per_1k = prices.get(model, 0.01)
        return (total_tokens / 1000.0) * price_per_1k
