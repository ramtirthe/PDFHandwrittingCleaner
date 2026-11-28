"""Job, file and health endpoints."""

from __future__ import annotations

import contextlib
import re
import uuid
from typing import Annotated, Literal, Protocol
from urllib.parse import quote

import pymupdf
import structlog
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, StreamingResponse
from redis.exceptions import RedisError

from app.api.deps import detector_dep, job_store_dep, settings_dep, storage_dep
from app.config import Settings
from app.models.schemas import JobCreate, JobProgress, JobRecord, JobState, JobStatus
from app.services.detector import HandwritingDetector
from app.services.job_store import JobStore
from app.services.storage import (
    StorageService,
    UploadTooLargeError,
    job_prefixes,
    upload_key,
)

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/api")

JobId = Annotated[str, PathParam(pattern=r"^[0-9a-f]{32}$")]
PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}
MULTIPART_OVERHEAD = 64 * 1024
REDIS_UNAVAILABLE = "Job store unavailable: cannot connect to Redis. Is redis-server running?"


class TaskQueue(Protocol):
    def enqueue(self, job_id: str) -> str: ...

    def revoke(self, task_id: str) -> None: ...

    def worker_count(self) -> int: ...


class CeleryTaskQueue:
    def enqueue(self, job_id: str) -> str:
        from app.workers.celery_app import process_pdf_task

        return str(process_pdf_task.delay(job_id).id)

    def revoke(self, task_id: str) -> None:
        from app.workers.celery_app import celery_app

        celery_app.control.revoke(task_id)

    def worker_count(self) -> int:
        from app.workers.celery_app import celery_app

        return len(celery_app.control.ping(timeout=1.0) or [])


def task_queue_dep() -> TaskQueue:
    return CeleryTaskQueue()


def _to_status(record: JobRecord) -> JobStatus:
    base = f"/api/files/{record.job_id}"
    return JobStatus(
        job_id=record.job_id,
        status=record.status,
        progress=JobProgress(page=record.page, total_pages=record.total_pages),
        original_url=f"{base}/original",
        cleaned_url=f"{base}/cleaned" if record.status is JobState.DONE else None,
        error=record.error,
        filename=record.filename,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _safe_filename(name: str | None) -> str:
    base = (name or "document.pdf").replace("\\", "/").rsplit("/", 1)[-1].strip() or "document.pdf"
    return base[:200]


def _content_disposition(disposition: str, filename: str) -> str:
    ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename) or "document.pdf"
    return f"{disposition}; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


def _cleanup(storage: StorageService, job_id: str) -> None:
    for prefix in job_prefixes(job_id):
        storage.delete_prefix(prefix)


@router.post("/jobs", status_code=202, response_model=JobCreate)
def create_job(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF to clean")],
    settings: Annotated[Settings, Depends(settings_dep)],
    storage: Annotated[StorageService, Depends(storage_dep)],
    store: Annotated[JobStore, Depends(job_store_dep)],
    queue: Annotated[TaskQueue, Depends(task_queue_dep)],
) -> JobCreate:
    max_bytes = settings.max_upload_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + MULTIPART_OVERHEAD:
        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit")

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    head = file.file.read(1024)
    file.file.seek(0)
    if content_type not in PDF_CONTENT_TYPES or b"%PDF-" not in head:
        raise HTTPException(415, "Only PDF files are supported")

    job_id = uuid.uuid4().hex
    key = upload_key(job_id)
    try:
        storage.put_stream(key, file.file, max_bytes=max_bytes)
    except UploadTooLargeError:
        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit") from None

    try:
        with pymupdf.open(stream=storage.get_bytes(key), filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("password-protected PDFs are not supported")
            total_pages = doc.page_count
        if total_pages == 0:
            raise ValueError("the PDF has no pages")
    except Exception as exc:
        _cleanup(storage, job_id)
        raise HTTPException(422, f"Unreadable PDF: {exc}") from None

    record = JobRecord(
        job_id=job_id,
        filename=_safe_filename(file.filename),
        total_pages=total_pages,
        original_key=key,
    )
    try:
        store.create(record)
    except RedisError as exc:
        log.error("job_store_unavailable", job_id=job_id, error=str(exc))
        _cleanup(storage, job_id)
        raise HTTPException(503, REDIS_UNAVAILABLE) from None
    try:
        task_id = queue.enqueue(job_id)
    except Exception as exc:
        log.error("enqueue_failed", job_id=job_id, error=str(exc))
        with contextlib.suppress(RedisError):
            store.delete(job_id)
        _cleanup(storage, job_id)
        raise HTTPException(503, "Job queue unavailable, please retry") from None
    store.update(job_id, task_id=task_id)

    log.info("job_created", job_id=job_id, total_pages=total_pages, filename=record.filename)
    return JobCreate(job_id=job_id, status_url=f"/api/jobs/{job_id}")


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: JobId, store: Annotated[JobStore, Depends(job_store_dep)]) -> JobStatus:
    record = store.get(job_id)
    if record is None:
        raise HTTPException(404, "Job not found")
    return _to_status(record)


@router.get("/files/{job_id}/{kind}")
def get_file(
    job_id: JobId,
    kind: Literal["original", "cleaned"],
    store: Annotated[JobStore, Depends(job_store_dep)],
    storage: Annotated[StorageService, Depends(storage_dep)],
    download: Annotated[bool, Query()] = False,
) -> StreamingResponse:
    record = store.get(job_id)
    if record is None:
        raise HTTPException(404, "Job not found")
    if kind == "cleaned":
        if record.status is not JobState.DONE or not record.cleaned_key:
            raise HTTPException(409, "Cleaned PDF is not ready yet")
        key = record.cleaned_key
        stem = record.filename[:-4] if record.filename.lower().endswith(".pdf") else record.filename
        filename = f"{stem}-cleaned.pdf"
    else:
        key = record.original_key
        filename = record.filename
    if not storage.exists(key):
        raise HTTPException(404, "File not found")

    return StreamingResponse(
        storage.iter_chunks(key),
        media_type="application/pdf",
        headers={
            "Content-Disposition": _content_disposition(
                "attachment" if download else "inline", filename
            ),
            "Content-Length": str(storage.size(key)),
            "Cache-Control": "private, max-age=300",
        },
    )


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(
    job_id: JobId,
    store: Annotated[JobStore, Depends(job_store_dep)],
    storage: Annotated[StorageService, Depends(storage_dep)],
    queue: Annotated[TaskQueue, Depends(task_queue_dep)],
) -> Response:
    record = store.get(job_id)
    if record is None:
        raise HTTPException(404, "Job not found")
    if record.task_id and record.status in (JobState.QUEUED, JobState.PROCESSING):
        try:
            queue.revoke(record.task_id)
        except Exception as exc:  # if the worker is running, it sees the deleted record and stops
            log.warning("revoke_failed", job_id=job_id, error=str(exc))
    store.delete(job_id)
    _cleanup(storage, job_id)
    log.info("job_deleted", job_id=job_id)
    return Response(status_code=204)


@router.get("/health/live")
def liveness() -> dict[str, str]:
    """Cheap process-level check used by the container healthcheck."""
    return {"status": "ok"}


@router.get("/health")
def health(
    settings: Annotated[Settings, Depends(settings_dep)],
    store: Annotated[JobStore, Depends(job_store_dep)],
    detector: Annotated[HandwritingDetector, Depends(detector_dep)],
    queue: Annotated[TaskQueue, Depends(task_queue_dep)],
) -> JSONResponse:
    try:
        redis_ok, redis_detail = store.ping(), "ok"
    except Exception as exc:
        redis_ok, redis_detail = False, f"unreachable: {exc}"

    if detector.name in ("azure", "hybrid"):
        azure_ok, azure_detail = detector.check_health()
    else:
        azure_ok, azure_detail = True, "skipped (DETECTOR_BACKEND=opencv)"

    # Without a worker, uploads are accepted but stay "queued" forever.
    workers = 0
    if redis_ok:
        try:
            workers = queue.worker_count()
            worker_detail = f"{workers} worker(s) online" if workers else "no Celery worker running"
        except Exception as exc:
            worker_detail = f"ping failed: {exc}"
    else:
        worker_detail = "skipped (Redis unreachable)"
    worker_ok = workers > 0

    healthy = redis_ok and azure_ok and worker_ok
    body = {
        "status": "ok" if healthy else "degraded",
        "detector_backend": settings.detector_backend.value,
        "inpaint_backend": settings.inpaint_backend.value,
        "checks": {
            "redis": {"ok": redis_ok, "detail": redis_detail},
            "azure": {"ok": azure_ok, "detail": azure_detail},
            "worker": {"ok": worker_ok, "detail": worker_detail},
        },
    }
    return JSONResponse(body, status_code=200 if healthy else 503)
