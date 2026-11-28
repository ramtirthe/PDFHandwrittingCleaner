"""Blob storage behind an interface so an S3 implementation can replace local disk later.

Keys are forward-slash paths such as ``uploads/<job_id>/original.pdf``. An S3
implementation would map them one-to-one onto object keys.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from app.config import Settings, StorageBackend

DEFAULT_CHUNK_SIZE = 1024 * 1024


class StorageError(Exception):
    pass


class ObjectNotFoundError(StorageError):
    pass


class UploadTooLargeError(StorageError):
    pass


def upload_key(job_id: str) -> str:
    return f"uploads/{job_id}/original.pdf"


def output_key(job_id: str) -> str:
    return f"outputs/{job_id}/cleaned.pdf"


def page_key(job_id: str, page_number: int) -> str:
    return f"outputs/{job_id}/pages/page-{page_number:04d}.png"


def job_prefixes(job_id: str) -> list[str]:
    return [f"uploads/{job_id}/", f"outputs/{job_id}/"]


class StorageService(ABC):
    @abstractmethod
    def put_bytes(self, key: str, data: bytes) -> None: ...

    @abstractmethod
    def put_stream(self, key: str, stream: BinaryIO, max_bytes: int | None = None) -> int:
        """Copy a stream into storage and return the bytes written.

        Raises UploadTooLargeError (and stores nothing) if the stream is larger than max_bytes.
        """

    @abstractmethod
    def get_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def iter_chunks(self, key: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def size(self, key: str) -> int: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> int:
        """Delete every object under prefix and return how many were removed."""


class LocalStorage(StorageService):
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        for sub in ("uploads", "outputs"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if path != self.root and not path.is_relative_to(self.root):
            raise StorageError(f"Key escapes storage root: {key!r}")
        return path

    def _atomic_writer(self, path: Path) -> tuple[BinaryIO, Path]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        return os.fdopen(fd, "wb"), Path(tmp)

    def put_bytes(self, key: str, data: bytes) -> None:
        path = self._path(key)
        handle, tmp = self._atomic_writer(path)
        try:
            with handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def put_stream(self, key: str, stream: BinaryIO, max_bytes: int | None = None) -> int:
        path = self._path(key)
        handle, tmp = self._atomic_writer(path)
        written = 0
        try:
            with handle:
                while chunk := stream.read(DEFAULT_CHUNK_SIZE):
                    written += len(chunk)
                    if max_bytes is not None and written > max_bytes:
                        raise UploadTooLargeError(f"Upload exceeds {max_bytes} bytes")
                    handle.write(chunk)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return written

    def get_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFoundError(key)
        return path.read_bytes()

    def iter_chunks(self, key: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]:
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFoundError(key)
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                yield chunk

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def size(self, key: str) -> int:
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFoundError(key)
        return path.stat().st_size

    def delete_prefix(self, prefix: str) -> int:
        path = self._path(prefix)
        if path == self.root:
            raise StorageError("Refusing to delete the storage root")
        if path.is_file():
            path.unlink()
            return 1
        if not path.is_dir():
            return 0
        count = sum(1 for p in path.rglob("*") if p.is_file())
        shutil.rmtree(path)
        return count


def build_storage(settings: Settings) -> StorageService:
    if settings.storage_backend is StorageBackend.LOCAL:
        return LocalStorage(settings.storage_root)
    raise ValueError(f"Unsupported storage backend: {settings.storage_backend}")
