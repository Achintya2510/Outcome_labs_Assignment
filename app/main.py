import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.extraction import extract_document
from app.jobs import JobManager
from app.models import JobStatus, StoredJob

MAX_FILE_SIZE = 50 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv"}


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        self.status_code = status_code
        self.code = code
        self.message = message


def _public_job(job: StoredJob) -> JobStatus:
    return JobStatus.model_validate(job.model_dump())


@asynccontextmanager
async def lifespan(_: FastAPI):
    manager = JobManager(get_settings(), extract_document)
    manager.start()
    app.state.manager = manager
    try:
        yield
    finally:
        manager.shutdown()


app = FastAPI(
    title="Outcome Document Extraction Service",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(ApiError)
async def api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.code, "message": exc.message},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.post("/jobs", response_model=JobStatus, status_code=202)
async def create_job(
    file: UploadFile = File(...),
    field_schema: str = Form(..., alias="schema"),
    webhook_url: str | None = Form(None),
    organization_id: str | None = Header(None, alias="X-Organization-Id"),
) -> JobStatus:
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ApiError(400, "UNSUPPORTED_FILE_TYPE", "file must be PDF, DOCX, XLSX, or CSV")
    try:
        schema_data = json.loads(field_schema)
    except json.JSONDecodeError as exc:
        raise ApiError(400, "INVALID_SCHEMA", f"schema is not valid JSON: {exc.msg}") from exc
    _validate_schema(schema_data)
    webhook_url = webhook_url.strip() if webhook_url else None
    if webhook_url:
        parsed_url = urlsplit(webhook_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ApiError(400, "INVALID_WEBHOOK_URL", "webhook_url must be an HTTP(S) URL")

    job_id = uuid4().hex
    settings = get_settings()
    destination = settings.upload_dir / f"{job_id}{extension}"
    size = 0
    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    raise ApiError(413, "FILE_TOO_LARGE", "file exceeds the 50 MB limit")
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    if size == 0:
        destination.unlink(missing_ok=True)
        raise ApiError(400, "EMPTY_FILE", "uploaded file is empty")

    manager: JobManager = app.state.manager
    job = manager.submit(
        job_id=job_id,
        organization_id=organization_id,
        file_path=destination,
        filename=filename,
        schema_data=schema_data,
        webhook_url=webhook_url,
    )
    return _public_job(job)


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(
    job_id: str,
    organization_id: str | None = Header(None, alias="X-Organization-Id"),
) -> JobStatus:
    manager: JobManager = app.state.manager
    job = manager.store.get(job_id, organization_id)
    if job is None:
        raise ApiError(404, "JOB_NOT_FOUND", "job does not exist")
    return _public_job(job)


def _validate_schema(schema_data: Any) -> None:
    if not isinstance(schema_data, dict):
        raise ApiError(400, "INVALID_SCHEMA", "schema must be a JSON object")
    if not isinstance(schema_data.get("name"), str) or not schema_data["name"].strip():
        raise ApiError(400, "INVALID_SCHEMA", "schema.name must be a non-empty string")
    fields = schema_data.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise ApiError(400, "INVALID_SCHEMA", "schema.fields must be a non-empty object")
    primary_count = 0
    for key, definition in fields.items():
        if not isinstance(key, str) or not key or not isinstance(definition, dict):
            raise ApiError(400, "INVALID_SCHEMA", "each field must be a named object")
        if not isinstance(definition.get("name"), str) or not isinstance(
            definition.get("description"), str
        ):
            raise ApiError(
                400,
                "INVALID_SCHEMA",
                f"field {key!r} must contain string name and description values",
            )
        primary_count += definition.get("primary") is True
    if primary_count > 1:
        raise ApiError(400, "INVALID_SCHEMA", "schema may contain at most one primary field")

