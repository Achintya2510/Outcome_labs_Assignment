import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.models import ErrorInfo, JobState, StoredJob


class JobStore:
    def __init__(self, database_path: Path):
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    organization_id TEXT,
                    status TEXT NOT NULL,
                    stage TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    schema_json TEXT NOT NULL,
                    webhook_url TEXT,
                    result_json TEXT,
                    error_json TEXT
                )
                """
            )

    def create(
        self,
        *,
        job_id: str,
        organization_id: str | None,
        file_path: str,
        filename: str,
        schema_data: dict[str, Any],
        webhook_url: str | None,
    ) -> StoredJob:
        now = datetime.now(UTC)
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    job_id, organization_id, status, created_at, updated_at,
                    file_path, filename, schema_json, webhook_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    organization_id,
                    JobState.PENDING,
                    now.isoformat(),
                    now.isoformat(),
                    file_path,
                    filename,
                    json.dumps(schema_data),
                    webhook_url,
                ),
            )
        job = self.get(job_id, organization_id)
        if job is None:  # pragma: no cover - defensive database check
            raise RuntimeError("job was not persisted")
        return job

    def get(self, job_id: str, organization_id: str | None = None) -> StoredJob | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM jobs
                WHERE job_id = ? AND organization_id IS ?
                """,
                (job_id, organization_id),
            ).fetchone()
        return self._from_row(row) if row else None

    def recoverable(self) -> list[StoredJob]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE status IN (?, ?)",
                (JobState.PENDING, JobState.RUNNING),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def transition(
        self,
        job_id: str,
        status: JobState,
        *,
        stage: str | None = None,
        result: dict[str, Any] | None = None,
        error: ErrorInfo | None = None,
    ) -> bool:
        now = datetime.now(UTC).isoformat()
        with self._connection() as connection:
            current = connection.execute(
                "SELECT status FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if current is None or JobState(current["status"]).terminal:
                return False
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, stage = ?, updated_at = ?, result_json = ?, error_json = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    stage,
                    now,
                    json.dumps(result) if result is not None else None,
                    error.model_dump_json() if error is not None else None,
                    job_id,
                ),
            )
        return True

    @staticmethod
    def _from_row(row: sqlite3.Row) -> StoredJob:
        return StoredJob(
            job_id=row["job_id"],
            organization_id=row["organization_id"],
            status=JobState(row["status"]),
            stage=row["stage"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            file_path=row["file_path"],
            filename=row["filename"],
            schema_data=json.loads(row["schema_json"]),
            webhook_url=row["webhook_url"],
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error=ErrorInfo.model_validate_json(row["error_json"])
            if row["error_json"]
            else None,
        )

