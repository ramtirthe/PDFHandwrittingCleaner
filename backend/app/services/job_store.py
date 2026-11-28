"""Job records in Redis, keyed by job_id, so they survive API and worker restarts."""

from __future__ import annotations

from typing import Any

import redis

from app.models.schemas import JobRecord, utcnow

KEY_PREFIX = "pdfcleaner:job:"


class JobStore:
    def __init__(self, client: redis.Redis, ttl_seconds: int) -> None:
        self._redis = client
        self._ttl = ttl_seconds

    @staticmethod
    def key(job_id: str) -> str:
        return f"{KEY_PREFIX}{job_id}"

    def create(self, record: JobRecord) -> None:
        created = self._redis.set(
            self.key(record.job_id), record.model_dump_json(), ex=self._ttl, nx=True
        )
        if not created:
            raise ValueError(f"Job {record.job_id} already exists")

    def get(self, job_id: str) -> JobRecord | None:
        raw = self._redis.get(self.key(job_id))
        if raw is None:
            return None
        return JobRecord.model_validate_json(raw)

    def exists(self, job_id: str) -> bool:
        return bool(self._redis.exists(self.key(job_id)))

    # The changes are field names of JobRecord with mixed value types, so they are typed as Any.
    # model_validate below checks each one.
    def update(self, job_id: str, **changes: Any) -> JobRecord | None:
        """Apply changes to an existing record. Returns None if the job was deleted.

        Uses SET XX so a job that was deleted while it was processing is not brought back.
        """
        current = self.get(job_id)
        if current is None:
            return None
        updated = JobRecord.model_validate(
            {**current.model_dump(), **changes, "updated_at": utcnow()}
        )
        ok = self._redis.set(self.key(job_id), updated.model_dump_json(), xx=True, keepttl=True)
        return updated if ok else None

    def delete(self, job_id: str) -> bool:
        return bool(self._redis.delete(self.key(job_id)))

    def ping(self) -> bool:
        return bool(self._redis.ping())


def build_redis(url: str) -> redis.Redis:
    return redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=3)
