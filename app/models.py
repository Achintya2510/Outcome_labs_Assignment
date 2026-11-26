from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel


class JobState(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"

    @property
    def terminal(self) -> bool:
        return self in {self.SUCCESS, self.PARTIAL, self.FAILED}


class ErrorInfo(BaseModel):
    code: str
    message: str


class JobStatus(BaseModel):
    job_id: str
    status: JobState
    created_at: datetime
    updated_at: datetime
    stage: str | None = None
    result: dict[str, Any] | None = None
    error: ErrorInfo | None = None


class StoredJob(JobStatus):
    organization_id: str | None = None
    file_path: str
    filename: str
    schema_data: dict[str, Any]
    webhook_url: str | None = None

