"""Celery application and the PDF processing task."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import structlog
from celery import Celery, Task
from celery.signals import setup_logging

from app.config import get_settings
from app.logging_config import configure_logging
from app.models.schemas import JobState
from app.services.cleaner import build_inpainter
from app.services.detector import build_detector
from app.services.job_store import JobStore, build_redis
from app.services.pdf_processor import PdfProcessingError, PdfProcessor
from app.services.storage import StorageService, build_storage, job_prefixes, output_key

settings = get_settings()  # raises ConfigurationError on bad config, so the worker fails fast

celery_app = Celery("pdfcleaner", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Acknowledge only after the task finishes, so a job running when a worker dies is
    # redelivered. The job record itself is in Redis and survives the restart.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    result_expires=24 * 3600,
    broker_transport_options={"visibility_timeout": 3600},
    broker_connection_retry_on_startup=True,
)

log = structlog.get_logger(__name__)


@setup_logging.connect
def _setup_logging(**_: Any) -> None:
    configure_logging(settings.log_level, settings.log_json)


class JobCancelledError(Exception):
    pass


@lru_cache
def _job_store() -> JobStore:
    return JobStore(build_redis(settings.redis_url), settings.job_ttl_seconds)


@lru_cache
def _storage() -> StorageService:
    return build_storage(settings)


@lru_cache
def _processor() -> PdfProcessor:
    return PdfProcessor(
        detector=build_detector(settings),
        inpainter=build_inpainter(settings),
        storage=_storage(),
        dpi=settings.render_dpi,
        dilate_iterations=settings.mask_dilate_iterations,
        max_retries=settings.detect_max_retries,
        retry_backoff_seconds=settings.detect_retry_backoff_seconds,
    )


def _purge_files(job_id: str) -> None:
    for prefix in job_prefixes(job_id):
        _storage().delete_prefix(prefix)


@celery_app.task(bind=True, name="pdfcleaner.process_pdf")
def process_pdf_task(self: Task, job_id: str) -> dict[str, Any]:
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(job_id=job_id, task_id=self.request.id)
    store = _job_store()

    record = store.get(job_id)
    if record is None:
        log.info("job_missing_skipping")
        return {"job_id": job_id, "status": "cancelled"}
    if record.status is JobState.DONE:
        log.info("job_already_done_skipping")  # redelivered after a worker restart
        return {"job_id": job_id, "status": "done"}

    store.update(job_id, status=JobState.PROCESSING, page=0, error=None)

    def on_progress(page: int, total: int) -> None:
        if store.update(job_id, status=JobState.PROCESSING, page=page, total_pages=total) is None:
            raise JobCancelledError
        self.update_state(state="PROGRESS", meta={"page": page, "total_pages": total})

    try:
        result = _processor().process(
            job_id, record.original_key, output_key(job_id), on_progress=on_progress
        )
    except JobCancelledError:
        log.info("job_cancelled_during_processing")
        _purge_files(job_id)
        return {"job_id": job_id, "status": "cancelled"}
    except PdfProcessingError as exc:
        log.error("job_failed", error=str(exc))
        store.update(job_id, status=JobState.FAILED, error=str(exc))
        return {"job_id": job_id, "status": "failed", "error": str(exc)}
    except Exception as exc:
        log.exception("job_crashed")
        message = f"Unexpected error: {exc}"
        store.update(job_id, status=JobState.FAILED, error=message)
        return {"job_id": job_id, "status": "failed", "error": message}

    done = store.update(
        job_id,
        status=JobState.DONE,
        page=result.total_pages,
        total_pages=result.total_pages,
        cleaned_key=result.output_key,
    )
    if done is None:  # deleted while the last page was being written
        _purge_files(job_id)
        return {"job_id": job_id, "status": "cancelled"}
    log.info("job_done", total_pages=result.total_pages)
    return {"job_id": job_id, "status": "done", "total_pages": result.total_pages}
