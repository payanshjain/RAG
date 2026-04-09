"""
rag/improvement/policy/storage.py

SQLite-based persistence for feedback, evaluations, and policy updates.
"""

import asyncio
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from uuid import UUID

from ..config import StorageConfig
from ..errors import StorageError
from ..models import EvaluationResult, FeedbackSignal, ImprovementMetrics, PolicyUpdate

logger = logging.getLogger(__name__)


class Storage:
    """
    SQLite backend for persisting all improvement loop data.
    
    Tables:
      - feedback_signals
      - evaluation_results
      - policy_updates
    """

    def __init__(self, config: StorageConfig) -> None:
        self._config = config
        self._db_path = Path(config.sqlite_path)
        self._conn: Optional[sqlite3.Connection] = None
        
    async def initialize(self) -> None:
        """Create DB and tables if they don't exist."""
        # SQLite operations are sync — run in thread
        await asyncio.to_thread(self._create_tables)
        logger.info("Storage initialized | db=%s", self._db_path)

    def _create_tables(self) -> None:
        """Create schema."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path))
        
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback_signals (
                query_id TEXT NOT NULL,
                response_id TEXT NOT NULL,
                feedback_type TEXT NOT NULL,
                value REAL NOT NULL,
                metadata TEXT,
                timestamp TEXT NOT NULL
            )
        """)
        
        conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_results (
                query_id TEXT NOT NULL,
                response_id TEXT NOT NULL,
                faithfulness REAL,
                answer_relevance REAL,
                context_relevance REAL,
                context_precision REAL,
                overall_score REAL,
                evaluated_at TEXT NOT NULL,
                evaluator_model TEXT,
                metadata TEXT
            )
        """)
        
        conn.execute("""
            CREATE TABLE IF NOT EXISTS policy_updates (
                update_id TEXT PRIMARY KEY,
                strategy TEXT NOT NULL,
                previous_config TEXT,
                new_config TEXT,
                delta TEXT,
                trigger_reason TEXT,
                metrics_summary TEXT,
                applied_at TEXT NOT NULL
            )
        """)
        
        conn.commit()
        conn.close()

    async def store_feedback(self, signal: FeedbackSignal) -> None:
        """Store a feedback signal."""
        try:
            await asyncio.to_thread(
                self._insert_feedback,
                signal,
            )
        except Exception as exc:
            raise StorageError("Failed to store feedback signal") from exc

    def _insert_feedback(self, signal: FeedbackSignal) -> None:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute(
            """
            INSERT INTO feedback_signals 
            (query_id, response_id, feedback_type, value, metadata, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(signal.query_id),
                str(signal.response_id),
                signal.feedback_type.value,
                signal.value,
                json.dumps(signal.metadata),
                signal.timestamp.isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    async def store_evaluation(self, result: EvaluationResult) -> None:
        """Store an evaluation result."""
        try:
            await asyncio.to_thread(
                self._insert_evaluation,
                result,
            )
        except Exception as exc:
            raise StorageError("Failed to store evaluation result") from exc

    def _insert_evaluation(self, result: EvaluationResult) -> None:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute(
            """
            INSERT INTO evaluation_results
            (query_id, response_id, faithfulness, answer_relevance, 
             context_relevance, context_precision, overall_score,
             evaluated_at, evaluator_model, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(result.query_id),
                str(result.response_id),
                result.faithfulness,
                result.answer_relevance,
                result.context_relevance,
                result.context_precision,
                result.overall_score,
                result.evaluated_at.isoformat(),
                result.evaluator_model,
                json.dumps(result.metadata),
            ),
        )
        conn.commit()
        conn.close()

    async def store_policy_update(self, update: PolicyUpdate) -> None:
        """Store a policy update record."""
        try:
            await asyncio.to_thread(
                self._insert_policy_update,
                update,
            )
        except Exception as exc:
            raise StorageError("Failed to store policy update") from exc

    def _insert_policy_update(self, update: PolicyUpdate) -> None:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute(
            """
            INSERT INTO policy_updates
            (update_id, strategy, previous_config, new_config, delta,
             trigger_reason, metrics_summary, applied_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(update.update_id),
                update.strategy.value,
                json.dumps(update.previous_config),
                json.dumps(update.new_config),
                json.dumps(update.delta),
                update.trigger_reason,
                json.dumps(update.metrics_summary),
                update.applied_at.isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    async def get_unevaluated_count(self) -> int:
        """
        Get count of evaluations since last policy update.
        Used to decide when to trigger batch updates.
        """
        try:
            return await asyncio.to_thread(self._count_since_last_update)
        except Exception as exc:
            raise StorageError("Failed to count evaluations") from exc

    def _count_since_last_update(self) -> int:
        conn = sqlite3.connect(str(self._db_path))
        
        # Get timestamp of last policy update
        cursor = conn.execute(
            "SELECT MAX(applied_at) FROM policy_updates"
        )
        last_update = cursor.fetchone()[0]
        
        if last_update is None:
            # No updates yet — count all evaluations
            cursor = conn.execute("SELECT COUNT(*) FROM evaluation_results")
        else:
            # Count evaluations since last update
            cursor = conn.execute(
                "SELECT COUNT(*) FROM evaluation_results WHERE evaluated_at > ?",
                (last_update,),
            )
        
        count = cursor.fetchone()[0]
        conn.close()
        return count

    async def get_recent_metrics(
        self,
        limit: int = 100,
    ) -> ImprovementMetrics:
        """
        Compute aggregated metrics over the most recent N evaluations.
        """
        try:
            return await asyncio.to_thread(self._compute_metrics, limit)
        except Exception as exc:
            raise StorageError("Failed to compute metrics") from exc

    def _compute_metrics(self, limit: int) -> ImprovementMetrics:
        conn = sqlite3.connect(str(self._db_path))
        
        # Get recent evaluations
        cursor = conn.execute(
            """
            SELECT faithfulness, answer_relevance, context_relevance,
                   context_precision, overall_score, evaluated_at
            FROM evaluation_results
            ORDER BY evaluated_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        
        if not rows:
            conn.close()
            raise StorageError("No evaluation data available")
        
        # Compute means
        mean_faith = sum(r[0] for r in rows) / len(rows)
        mean_ans = sum(r[1] for r in rows) / len(rows)
        mean_ctx = sum(r[2] for r in rows) / len(rows)
        mean_prec = sum(r[3] for r in rows) / len(rows)
        mean_overall = sum(r[4] for r in rows) / len(rows)
        
        # Get feedback counts
        cursor = conn.execute(
            """
            SELECT feedback_type, COUNT(*) 
            FROM feedback_signals
            WHERE feedback_type IN ('thumbs_up', 'thumbs_down')
            GROUP BY feedback_type
            """
        )
        feedback_counts = dict(cursor.fetchall())
        thumbs_up = feedback_counts.get("thumbs_up", 0)
        thumbs_down = feedback_counts.get("thumbs_down", 0)
        total_thumbs = thumbs_up + thumbs_down
        thumbs_up_rate = thumbs_up / total_thumbs if total_thumbs > 0 else 0.0
        
        conn.close()
        
        return ImprovementMetrics(
            time_window_start=datetime.fromisoformat(rows[-1][5]),
            time_window_end=datetime.fromisoformat(rows[0][5]),
            total_queries=limit,  # Approximation
            total_evaluations=len(rows),
            total_feedback_signals=total_thumbs,
            mean_faithfulness=mean_faith,
            mean_answer_relevance=mean_ans,
            mean_context_relevance=mean_ctx,
            mean_context_precision=mean_prec,
            mean_overall_score=mean_overall,
            thumbs_up_count=thumbs_up,
            thumbs_down_count=thumbs_down,
            thumbs_up_rate=thumbs_up_rate,
        )