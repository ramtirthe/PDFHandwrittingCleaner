"""Singletons injected into FastAPI routes. Tests override them through app.dependency_overrides."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.services.detector import HandwritingDetector, build_detector
from app.services.job_store import JobStore, build_redis
from app.services.storage import StorageService, build_storage


def settings_dep() -> Settings:
    return get_settings()


@lru_cache
def _job_store() -> JobStore:
    s = get_settings()
    return JobStore(build_redis(s.redis_url), s.job_ttl_seconds)


@lru_cache
def _storage() -> StorageService:
    return build_storage(get_settings())


@lru_cache
def _detector() -> HandwritingDetector:
    return build_detector(get_settings())


def job_store_dep() -> JobStore:
    return _job_store()


def storage_dep() -> StorageService:
    return _storage()


def detector_dep() -> HandwritingDetector:
    return _detector()
