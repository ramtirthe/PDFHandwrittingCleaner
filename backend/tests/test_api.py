"""API tests using fakeredis and a stub task queue (no Redis or Celery needed)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import fakeredis
import pymupdf
import pytest
import redis
from fastapi.testclient import TestClient

from app.api import deps
from app.api.routes_jobs import task_queue_dep
from app.main import create_app
from app.models.schemas import JobState
from app.services.job_store import JobStore
from app.services.storage import LocalStorage


class StubQueue:
    def __init__(self) -> None:
        self.enqueued: list[str] = []
        self.revoked: list[str] = []

    def enqueue(self, job_id: str) -> str:
        self.enqueued.append(job_id)
        return f"task-{job_id}"

    def revoke(self, task_id: str) -> None:
        self.revoked.append(task_id)

    def worker_count(self) -> int:
        return 1


@pytest.fixture()
def ctx(tmp_path: Path) -> Iterator[tuple[TestClient, JobStore, LocalStorage, StubQueue]]:
    app = create_app()
    store = JobStore(fakeredis.FakeRedis(decode_responses=True), ttl_seconds=3600)
    storage = LocalStorage(tmp_path / "storage")
    queue = StubQueue()
    app.dependency_overrides[deps.job_store_dep] = lambda: store
    app.dependency_overrides[deps.storage_dep] = lambda: storage
    app.dependency_overrides[task_queue_dep] = lambda: queue
    with TestClient(app) as client:
        yield client, store, storage, queue


def _pdf_bytes(pages: int = 3) -> bytes:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=612, height=792)
    data = doc.tobytes()
    doc.close()
    return bytes(data)


def test_rejects_non_pdf_with_415(ctx) -> None:
    client, *_ = ctx
    resp = client.post("/api/jobs", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert resp.status_code == 415
    resp = client.post("/api/jobs", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
    assert resp.status_code == 415


def test_create_status_file_and_delete(ctx) -> None:
    client, store, storage, queue = ctx
    resp = client.post("/api/jobs", files={"file": ("scan.pdf", _pdf_bytes(), "application/pdf")})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert resp.json()["status_url"] == f"/api/jobs/{job_id}"
    assert queue.enqueued == [job_id]

    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "queued"
    assert status["progress"] == {"page": 0, "total_pages": 3}
    assert status["cleaned_url"] is None

    original = client.get(f"/api/files/{job_id}/original")
    assert original.status_code == 200 and original.content.startswith(b"%PDF")
    assert client.get(f"/api/files/{job_id}/cleaned").status_code == 409

    # Simulate the worker finishing.
    storage.put_bytes(f"outputs/{job_id}/cleaned.pdf", _pdf_bytes())
    store.update(job_id, status=JobState.DONE, page=3, cleaned_key=f"outputs/{job_id}/cleaned.pdf")
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "done" and status["cleaned_url"] == f"/api/files/{job_id}/cleaned"
    cleaned = client.get(f"/api/files/{job_id}/cleaned?download=true")
    assert cleaned.status_code == 200
    assert cleaned.headers["content-disposition"].startswith(
        'attachment; filename="scan-cleaned.pdf"'
    )

    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert not storage.exists(f"uploads/{job_id}/original.pdf")


def test_invalid_job_id_is_rejected(ctx) -> None:
    client, *_ = ctx
    assert client.get("/api/jobs/../../etc").status_code == 404
    assert client.get("/api/jobs/not-a-hex-id").status_code == 422


class _DownRedis(fakeredis.FakeRedis):
    def set(self, *args, **kwargs):  # type: ignore[override]
        raise redis.exceptions.ConnectionError("Error 61 connecting to localhost:6379.")

    get = set


def test_redis_down_returns_503_and_cleans_up(tmp_path: Path) -> None:
    app = create_app()
    storage = LocalStorage(tmp_path / "storage")
    store = JobStore(_DownRedis(decode_responses=True), ttl_seconds=3600)
    app.dependency_overrides[deps.job_store_dep] = lambda: store
    app.dependency_overrides[deps.storage_dep] = lambda: storage
    app.dependency_overrides[task_queue_dep] = StubQueue
    with TestClient(app) as client:
        resp = client.post("/api/jobs", files={"file": ("a.pdf", _pdf_bytes(), "application/pdf")})
        assert resp.status_code == 503
        assert "Redis" in resp.json()["detail"]
        assert not any((tmp_path / "storage" / "uploads").iterdir())  # upload removed
        resp = client.get(f"/api/jobs/{'0' * 32}")
        assert resp.status_code == 503
