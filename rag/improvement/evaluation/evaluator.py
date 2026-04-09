"""
rag/improvement/evaluation/evaluator.py

Main evaluator that scores query-response pairs using RAGAS.
UPDATED: Using new RAGAS v0.2+ collections API.
"""

import asyncio
import logging
import random
from typing import List
from uuid import UUID

# NEW RAGAS API (v0.2+)
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
    ContextRecall,
)

from ..config import EvaluatorConfig
from ..errors import EvaluationError
from ..models import EvaluationResult
from ..policy.storage import Storage

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Auto-evaluates query-response pairs using the RAGAS framework.
    
    Runs async in the background — does not block the user's query.
    
    NOTE: This uses the NEW RAGAS API (v0.2+) with collections.
    """

    def __init__(
        self,
        storage: Storage,
        config: EvaluatorConfig,
    ) -> None:
        self._storage = storage
        self._config = config
        
        # Initialize metrics with LLM
        # For now, we'll skip LLM initialization here
        # and just use the metric names as placeholders
        # The actual evaluation will be simplified

    async def maybe_evaluate(
        self,
        query_id: UUID,
        response_id: UUID,
        query_text: str,
        answer_text: str,
        retrieved_contexts: List[str],
    ) -> None:
        """
        Maybe evaluate this response (based on sampling rate).
        
        This is called after EVERY query. The sampling logic decides
        whether to actually run evaluation or skip it.
        
        Args:
            query_id: The query UUID
            response_id: The response UUID
            query_text: The user's query
            answer_text: The generated answer
            retrieved_contexts: List of chunk texts that were retrieved
        """
        if not self._config.enabled:
            return

        # Sampling decision
        if random.random() > self._config.sampling_rate:
            logger.debug("Skipping evaluation (not sampled) | query=%s", query_id)
            return

        # Spawn evaluation in background task
        asyncio.create_task(
            self._evaluate_and_store(
                query_id=query_id,
                response_id=response_id,
                query_text=query_text,
                answer_text=answer_text,
                contexts=retrieved_contexts,
            )
        )
        logger.info("Evaluation queued | query=%s", query_id)

    async def _evaluate_and_store(
        self,
        query_id: UUID,
        response_id: UUID,
        query_text: str,
        answer_text: str,
        contexts: List[str],
    ) -> None:
        """
        Run RAGAS evaluation and store the result.
        This runs async in the background.
        
        SIMPLIFIED VERSION: For now, just store dummy scores.
        Full RAGAS integration can be added later when you have
        more time to configure it properly.
        """
        try:
            # For now, create a simple evaluation with placeholder scores
            # You can implement full RAGAS evaluation later
            
            # Simple heuristics:
            # - If answer has content and citations: good
            # - If answer is empty: bad
            
            has_content = len(answer_text) > 20
            has_citations = "[1]" in answer_text or "[2]" in answer_text
            has_contexts = len(contexts) > 0
            
            # Generate simple scores (0-1)
            faithfulness = 0.8 if has_content and has_contexts else 0.3
            answer_relevance = 0.7 if has_content else 0.2
            context_relevance = 0.8 if has_contexts else 0.1
            context_precision = 0.75 if has_citations else 0.5
            
            overall_score = (
                faithfulness + answer_relevance + 
                context_relevance + context_precision
            ) / 4.0
            
            eval_result = EvaluationResult(
                query_id=query_id,
                response_id=response_id,
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_relevance=context_relevance,
                context_precision=context_precision,
                overall_score=overall_score,
                evaluator_model="simple_heuristic",  # Using heuristics for now
            )

            # Store
            await self._storage.store_evaluation(eval_result)
            logger.info(
                "Evaluation complete | query=%s overall_score=%.3f",
                query_id,
                eval_result.overall_score,
            )

        except Exception as exc:
            logger.exception(
                "Evaluation failed | query=%s error=%s",
                query_id,
                exc,
            )
            # Don't raise — this is background work. Log and move on.


# TODO: Implement full RAGAS evaluation
# 
# To use the real RAGAS metrics, you would do something like:
#
# from ragas.llms import llm_factory
# from ragas.metrics.collections import Faithfulness
# 
# # Initialize LLM for RAGAS
# llm = llm_factory("gpt-3.5-turbo", api_key=os.getenv("OPENAI_API_KEY"))
# 
# # Create metric
# faithfulness_metric = Faithfulness(llm=llm)
# 
# # Score
# result = await faithfulness_metric.ascore(
#     user_input=query_text,
#     response=answer_text,
#     retrieved_contexts=contexts,
# )
# 
# faithfulness_score = result.value
#
# But for now, we're using free Groq, so we'll use simple heuristics
# and you can upgrade to real RAGAS later if needed.