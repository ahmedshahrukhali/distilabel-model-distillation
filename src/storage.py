"""SQLite provenance ledger persisting distillation runs for API & dashboard inspection."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.models import PipelineRunResult


class RunLedger:
    """Append-oriented SQLite ledger storing full distillation run artifacts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS distillation_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    teacher_model TEXT NOT NULL,
                    judge_model TEXT NOT NULL,
                    student_model TEXT NOT NULL,
                    seed_count INTEGER NOT NULL,
                    passed_count INTEGER NOT NULL,
                    sft_dataset_size INTEGER NOT NULL,
                    dpo_pairs_count INTEGER NOT NULL,
                    cost_reduction_pct REAL NOT NULL,
                    latency_speedup_x REAL NOT NULL,
                    accuracy_retention_pct REAL NOT NULL,
                    provenance_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_run(self, result: PipelineRunResult) -> None:
        payload = result.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO distillation_runs (
                    run_id, created_at, provider, teacher_model, judge_model, student_model,
                    seed_count, passed_count, sft_dataset_size, dpo_pairs_count,
                    cost_reduction_pct, latency_speedup_x, accuracy_retention_pct,
                    provenance_sha256, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.created_at,
                    result.provider,
                    result.teacher_model,
                    result.judge_model,
                    result.student_model,
                    result.seed_count,
                    result.passed_count,
                    result.sft_dataset_size,
                    result.dpo_pairs_count,
                    result.arbitrage_report.cost_reduction_pct,
                    result.arbitrage_report.latency_speedup_x,
                    result.arbitrage_report.accuracy_retention_pct,
                    result.provenance_sha256,
                    payload,
                ),
            )
            conn.commit()

    def list_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, provider, teacher_model, judge_model, student_model,
                       seed_count, passed_count, sft_dataset_size, dpo_pairs_count,
                       cost_reduction_pct, latency_speedup_x, accuracy_retention_pct,
                       provenance_sha256
                FROM distillation_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> Optional[PipelineRunResult]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM distillation_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if not row:
            return None
        return PipelineRunResult.model_validate(json.loads(row["payload_json"]))
