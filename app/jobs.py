import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import httpx

from app.config import Settings
from app.models import ErrorInfo, JobState, StoredJob
from app.store import JobStore

logger = logging.getLogger(__name__)

Extractor = Callable[[StoredJob, Settings, Callable[[str], None]], tuple[dict[str, Any], bool]]


class JobManager:
    def __init__(self, settings: Settings, extractor: Extractor):
        self.settings = settings
        self.store = JobStore(settings.database_path)
        self.executor = ThreadPoolExecutor(
            max_workers=settings.max_workers, thread_name_prefix="extractor"
        )
        self.extractor = extractor

    def start(self) -> None:
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.store.initialize()
        for job in self.store.recoverable():
            self.executor.submit(self._run, job.job_id, job.organization_id)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)

    def submit(
        self,
        *,
        job_id: str,
        organization_id: str | None,
        file_path: Path,
        filename: str,
        schema_data: dict[str, Any],
        webhook_url: str | None,
    ) -> StoredJob:
        job = self.store.create(
            job_id=job_id,
            organization_id=organization_id,
            file_path=str(file_path),
            filename=filename,
            schema_data=schema_data,
            webhook_url=webhook_url,
        )
        self.executor.submit(self._run, job_id, organization_id)
        return job

    def _run(self, job_id: str, organization_id: str | None) -> None:
        job = self.store.get(job_id, organization_id)
        if job is None:
            logger.error("job %s disappeared before execution", job_id)
            return
        self.store.transition(job_id, JobState.RUNNING, stage="PARSING")
        deadline = threading.Timer(
            self.settings.job_timeout_seconds,
            self._mark_timed_out,
            args=(job_id,),
        )
        deadline.daemon = True
        deadline.start()

        def update_stage(stage: str) -> None:
            self.store.transition(job_id, JobState.RUNNING, stage=stage)

        try:
            result, partial = self.extractor(job, self.settings, update_stage)
            status = JobState.PARTIAL if partial else JobState.SUCCESS
            self.store.transition(job_id, status, result=result)
        except Exception as exc:  # worker boundary must always produce a terminal state
            logger.exception("job %s failed", job_id)
            self.store.transition(
                job_id,
                JobState.FAILED,
                error=ErrorInfo(code="EXTRACTION_FAILED", message=str(exc)[:1000]),
            )
        finally:
            deadline.cancel()
        final = self.store.get(job_id, organization_id)
        if final and final.webhook_url:
            self._deliver_webhook(final)

    def _mark_timed_out(self, job_id: str) -> None:
        logger.error("job %s exceeded its extraction deadline", job_id)
        self.store.transition(
            job_id,
            JobState.FAILED,
            error=ErrorInfo(
                code="JOB_TIMEOUT",
                message="job did not finish before the extraction deadline",
            ),
        )

    @staticmethod
    def _deliver_webhook(job: StoredJob) -> None:
        payload = job.model_dump(
            mode="json",
            exclude={"organization_id", "file_path", "filename", "schema_data", "webhook_url"},
            exclude_none=True,
        )
        try:
            with httpx.Client(timeout=10) as client:
                client.post(job.webhook_url, json=payload).raise_for_status()
        except Exception:
            logger.warning("webhook delivery failed for job %s", job.job_id, exc_info=True)

