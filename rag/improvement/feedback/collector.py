"""
rag/improvement/feedback/collector.py

Collects and stores user feedback signals.
"""

import logging
from typing import Optional
from uuid import UUID

from ..config import FeedbackCollectorConfig
from ..errors import FeedbackCollectionError
from ..models import FeedbackSignal, FeedbackType
from ..policy.storage import Storage

logger = logging.getLogger(__name__)


class FeedbackCollector:
    """
    Collects explicit (thumbs up/down) and implicit (dwell time, etc.)
    feedback signals and persists them.
    """

    def __init__(
        self,
        storage: Storage,
        config: FeedbackCollectorConfig,
    ) -> None:
        self._storage = storage
        self._config = config

    async def record_thumbs_up(
        self,
        query_id: UUID,
        response_id: UUID,
        user_id: Optional[str] = None,
    ) -> None:
        """Record an explicit thumbs-up."""
        await self._record_signal(
            query_id=query_id,
            response_id=response_id,
            feedback_type=FeedbackType.THUMBS_UP,
            value=1.0,
            metadata={"user_id": user_id} if user_id else {},
        )

    async def record_thumbs_down(
        self,
        query_id: UUID,
        response_id: UUID,
        user_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        """Record an explicit thumbs-down with optional reason."""
        metadata = {}
        if user_id:
            metadata["user_id"] = user_id
        if reason:
            metadata["reason"] = reason

        await self._record_signal(
            query_id=query_id,
            response_id=response_id,
            feedback_type=FeedbackType.THUMBS_DOWN,
            value=-1.0,
            metadata=metadata,
        )

    async def record_dwell_time(
        self,
        query_id: UUID,
        response_id: UUID,
        dwell_seconds: float,
    ) -> None:
        """Record how long the user spent reading the response."""
        await self._record_signal(
            query_id=query_id,
            response_id=response_id,
            feedback_type=FeedbackType.DWELL_TIME,
            value=dwell_seconds,
        )

    async def record_copy_action(
        self,
        query_id: UUID,
        response_id: UUID,
    ) -> None:
        """Record that the user copied the response text."""
        await self._record_signal(
            query_id=query_id,
            response_id=response_id,
            feedback_type=FeedbackType.COPY_ACTION,
            value=1.0,
        )

    async def record_followup_query(
        self,
        original_query_id: UUID,
        original_response_id: UUID,
        followup_query_id: UUID,
        time_delta_seconds: float,
    ) -> None:
        """Record a follow-up query (may indicate insufficient answer)."""
        await self._record_signal(
            query_id=original_query_id,
            response_id=original_response_id,
            feedback_type=FeedbackType.FOLLOWUP_QUERY,
            value=time_delta_seconds,
            metadata={"followup_query_id": str(followup_query_id)},
        )

    async def _record_signal(
        self,
        query_id: UUID,
        response_id: UUID,
        feedback_type: FeedbackType,
        value: float,
        metadata: dict = None,
    ) -> None:
        """Internal: persist a feedback signal to storage."""
        if not self._config.enabled:
            logger.debug("Feedback collection disabled. Skipping.")
            return

        signal = FeedbackSignal(
            query_id=query_id,
            response_id=response_id,
            feedback_type=feedback_type,
            value=value,
            metadata=metadata or {},
        )

        try:
            await self._storage.store_feedback(signal)
            logger.debug(
                "Feedback recorded | type=%s query=%s response=%s",
                feedback_type.value,
                query_id,
                response_id,
            )
        except Exception as exc:
            raise FeedbackCollectionError(
                f"Failed to store feedback signal: {feedback_type.value}"
            ) from exc