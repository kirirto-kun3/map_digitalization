from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator


TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
ACTIVE_STATUSES = (
    "queued",
    "validating",
    "segmenting",
    "vectorizing",
    "rendering",
    "finalizing",
)


@dataclass(frozen=True, slots=True)
class JobRecord:
    id: str
    status: str
    created_at: float
    updated_at: float
    expires_at: float
    input_filename: str
    input_original_name: str
    bbox: tuple[float, float, float, float] | None
    progress_stage: str | None
    progress_percent: float | None
    progress_message: str | None
    error_code: str | None
    error_message: str | None
    error_retryable: bool
    result: dict[str, Any] | None
    cancel_requested: bool
    started_at: float | None
    finished_at: float | None


class JobStore:
    """Small SQLite-backed queue. Every operation owns its connection."""

    def __init__(self, database_path: Path):
        self.database_path = database_path
        self._schema_lock = threading.Lock()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._schema_lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    input_filename TEXT NOT NULL,
                    input_original_name TEXT NOT NULL,
                    bbox_json TEXT,
                    progress_stage TEXT,
                    progress_percent REAL,
                    progress_message TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    error_retryable INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    started_at REAL,
                    finished_at REAL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS jobs_status_created_idx ON jobs(status, created_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS jobs_expires_idx ON jobs(expires_at)"
            )

    @staticmethod
    def _record(row: sqlite3.Row | None) -> JobRecord | None:
        if row is None:
            return None
        bbox_value = json.loads(row["bbox_json"]) if row["bbox_json"] else None
        result_value = json.loads(row["result_json"]) if row["result_json"] else None
        return JobRecord(
            id=row["id"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
            input_filename=row["input_filename"],
            input_original_name=row["input_original_name"],
            bbox=tuple(bbox_value) if bbox_value is not None else None,
            progress_stage=row["progress_stage"],
            progress_percent=row["progress_percent"],
            progress_message=row["progress_message"],
            error_code=row["error_code"],
            error_message=row["error_message"],
            error_retryable=bool(row["error_retryable"]),
            result=result_value,
            cancel_requested=bool(row["cancel_requested"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def create_job(
        self,
        *,
        job_id: str,
        input_filename: str,
        original_name: str,
        bbox: tuple[float, float, float, float] | None,
        ttl_seconds: int,
        queue_limit: int | None = None,
    ) -> JobRecord | None:
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if queue_limit is not None:
                placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
                row = connection.execute(
                    f"SELECT COUNT(*) AS count FROM jobs WHERE status IN ({placeholders})",
                    ACTIVE_STATUSES,
                ).fetchone()
                if int(row["count"]) >= queue_limit:
                    connection.rollback()
                    return None
            connection.execute(
                """
                INSERT INTO jobs (
                    id, status, created_at, updated_at, expires_at,
                    input_filename, input_original_name, bbox_json,
                    progress_stage, progress_percent, progress_message
                ) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, 'queued', 0, ?)
                """,
                (
                    job_id,
                    now,
                    now,
                    now + ttl_seconds,
                    input_filename,
                    original_name,
                    json.dumps(bbox) if bbox is not None else None,
                    "Задача ожидает запуска",
                ),
            )
            connection.commit()
        record = self.get_job(job_id)
        assert record is not None
        return record

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._record(row)

    def active_count(self) -> int:
        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS count FROM jobs WHERE status IN ({placeholders})",
                ACTIVE_STATUSES,
            ).fetchone()
        return int(row["count"])

    def status_counts(self) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}

    def recover_incomplete(self) -> int:
        """Requeue work interrupted by a service/container restart."""
        now = time.time()
        processing = tuple(status for status in ACTIVE_STATUSES if status != "queued")
        placeholders = ",".join("?" for _ in processing)
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET status = 'queued', updated_at = ?, progress_stage = 'queued',
                    progress_percent = 0, progress_message = ?, started_at = NULL
                WHERE status IN ({placeholders}) AND cancel_requested = 0
                """,
                (now, "Задача восстановлена после перезапуска", *processing),
            )
            connection.execute(
                f"""
                UPDATE jobs
                SET status = 'cancelled', updated_at = ?, finished_at = ?,
                    progress_stage = 'cancelled', progress_message = ?
                WHERE status IN ({placeholders}) AND cancel_requested = 1
                """,
                (now, now, "Задача отменена", *processing),
            )
        return cursor.rowcount

    def claim_next(self) -> JobRecord | None:
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT id FROM jobs
                WHERE status = 'queued' AND cancel_requested = 0
                ORDER BY created_at ASC LIMIT 1
                """
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                """
                UPDATE jobs
                SET status = 'validating', updated_at = ?, started_at = ?,
                    progress_stage = 'validating', progress_percent = 2,
                    progress_message = ?
                WHERE id = ? AND status = 'queued'
                """,
                (now, now, "Проверяем загруженную карту", row["id"]),
            )
            claimed = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (row["id"],)
            ).fetchone()
            connection.commit()
        return self._record(claimed)

    def update_progress(
        self,
        job_id: str,
        *,
        stage: str,
        percent: float,
        message: str | None,
    ) -> None:
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs SET status = ?, updated_at = ?, progress_stage = ?,
                    progress_percent = ?, progress_message = ?
                WHERE id = ? AND status NOT IN ('succeeded', 'failed', 'cancelled')
                """,
                (stage, now, stage, percent, message, job_id),
            )

    def complete_job(self, job_id: str, result: dict[str, Any], ttl_seconds: int) -> bool:
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'succeeded', updated_at = ?, finished_at = ?, expires_at = ?,
                    progress_stage = 'succeeded', progress_percent = 100,
                    progress_message = ?, result_json = ?, error_code = NULL,
                    error_message = NULL, error_retryable = 0
                WHERE id = ? AND status NOT IN ('succeeded', 'failed', 'cancelled')
                """,
                (
                    now,
                    now,
                    now + ttl_seconds,
                    "Обработка завершена",
                    json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                    job_id,
                ),
            )
        return cursor.rowcount == 1

    def fail_job(
        self,
        job_id: str,
        *,
        code: str,
        message: str,
        retryable: bool,
        ttl_seconds: int,
    ) -> bool:
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'failed', updated_at = ?, finished_at = ?, expires_at = ?,
                    progress_stage = 'failed', progress_message = ?, error_code = ?,
                    error_message = ?, error_retryable = ?
                WHERE id = ? AND status NOT IN ('succeeded', 'failed', 'cancelled')
                """,
                (
                    now,
                    now,
                    now + ttl_seconds,
                    message,
                    code,
                    message,
                    int(retryable),
                    job_id,
                ),
            )
        return cursor.rowcount == 1

    def cancel_job(self, job_id: str, ttl_seconds: int) -> JobRecord | None:
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'cancelled', cancel_requested = 1, updated_at = ?,
                    finished_at = ?, expires_at = ?, progress_stage = 'cancelled',
                    progress_message = ?
                WHERE id = ? AND status NOT IN ('succeeded', 'failed', 'cancelled')
                """,
                (now, now, now + ttl_seconds, "Задача отменена", job_id),
            )
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._record(row)

    def expired_terminal_jobs(self, now: float | None = None) -> list[JobRecord]:
        timestamp = time.time() if now is None else now
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('succeeded', 'failed', 'cancelled') AND expires_at <= ?
                """,
                (timestamp,),
            ).fetchall()
        return [record for row in rows if (record := self._record(row)) is not None]

    def delete_jobs(self, job_ids: Iterable[str]) -> None:
        ids = tuple(job_ids)
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as connection:
            connection.execute(f"DELETE FROM jobs WHERE id IN ({placeholders})", ids)
