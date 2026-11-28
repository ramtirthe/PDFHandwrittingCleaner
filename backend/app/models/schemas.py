"""Pydantic models for the API and for job records stored in Redis."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class JobState(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class JobProgress(BaseModel):
    page: int = Field(ge=0, description="Pages finished so far")
    total_pages: int = Field(ge=0)


class JobCreate(BaseModel):
    """Response to POST /api/jobs."""

    job_id: str
    status_url: str


class JobStatus(BaseModel):
    """Response to GET /api/jobs/{job_id}."""

    job_id: str
    status: JobState
    progress: JobProgress
    original_url: str
    cleaned_url: str | None = None
    error: str | None = None
    filename: str
    created_at: datetime
    updated_at: datetime


class PageStats(BaseModel):
    page_number: int
    polygons: int
    masked_area_pct: float
    has_text_layer: bool
    seconds: float


class JobResult(BaseModel):
    """What the PDF processor returns after a successful run."""

    job_id: str
    total_pages: int
    output_key: str
    pages: list[PageStats]


class JobRecord(BaseModel):
    """Job state stored in Redis under the job_id. It survives API and worker restarts."""

    job_id: str
    status: JobState = JobState.QUEUED
    filename: str
    page: int = 0
    total_pages: int = 0
    error: str | None = None
    original_key: str
    cleaned_key: str | None = None
    task_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
