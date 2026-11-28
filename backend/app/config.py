"""Application settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DetectorBackend(StrEnum):
    AZURE = "azure"
    HYBRID = "hybrid"  # Azure words + OpenCV strokes; needs the Azure credentials
    OPENCV = "opencv"


class InpaintBackend(StrEnum):
    OPENCV = "opencv"  # cv2.inpaint Navier-Stokes
    PAPER = "paper"  # fill with the local paper colour; no smearing on documents
    LAMA = "lama"


class StorageBackend(StrEnum):
    LOCAL = "local"


class ConfigurationError(RuntimeError):
    """Raised at startup when the configuration cannot work."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- General -----------------------------------------------------------
    app_name: str = "PDF Handwriting Cleaner"
    log_level: str = "INFO"
    log_json: bool = False
    cors_origins: str = "http://localhost:5174,http://localhost:8080"

    # --- Redis / Celery ----------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    job_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=60)

    # --- Storage -----------------------------------------------------------
    storage_backend: StorageBackend = StorageBackend.LOCAL
    storage_root: Path = Path("./storage")
    max_upload_mb: int = Field(default=50, ge=1)

    # --- Processing --------------------------------------------------------
    render_dpi: int = Field(default=300, ge=72, le=600)
    # hybrid (Azure words + layout rules) gives the cleanest results on worksheets.
    detector_backend: DetectorBackend = DetectorBackend.HYBRID
    # paper fill avoids smearing print that touches removed handwriting.
    inpaint_backend: InpaintBackend = InpaintBackend.PAPER
    inpaint_radius: int = Field(default=5, ge=1)
    mask_dilate_iterations: int = Field(default=2, ge=0)
    detect_max_retries: int = Field(default=3, ge=0)
    detect_retry_backoff_seconds: float = Field(default=2.0, ge=0)
    # OpenCV detector only: also remove mid-grey (pencil) strokes. Turn off for pages with
    # thin printed diagrams or line art, which scan the same grey and would be erased.
    opencv_pencil_detection: bool = True

    # --- Azure AI Document Intelligence ------------------------------------
    azure_docintel_endpoint: str = ""
    azure_docintel_key: SecretStr = SecretStr("")
    azure_docintel_model: str = "prebuilt-read"

    # --- Lama Cleaner / IOPaint (INPAINT_BACKEND=lama) ----------------------
    lama_url: str = "http://localhost:8080"
    lama_timeout_seconds: float = 120.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def validate_runtime(self) -> None:
        """Fail fast with an actionable message when the config cannot work."""
        if self.detector_backend in (DetectorBackend.AZURE, DetectorBackend.HYBRID):
            missing = []
            if not self.azure_docintel_endpoint.strip():
                missing.append("AZURE_DOCINTEL_ENDPOINT")
            if not self.azure_docintel_key.get_secret_value().strip():
                missing.append("AZURE_DOCINTEL_KEY")
            if missing:
                raise ConfigurationError(
                    f"DETECTOR_BACKEND={self.detector_backend.value} but {' and '.join(missing)} "
                    f"{'is' if len(missing) == 1 else 'are'} not set. "
                    "Set the Azure Document Intelligence endpoint and key (see README, "
                    "'Azure setup'), or set DETECTOR_BACKEND=opencv to use the "
                    "credential-free heuristic detector."
                )
            if not self.azure_docintel_endpoint.startswith("https://"):
                raise ConfigurationError(
                    "AZURE_DOCINTEL_ENDPOINT must be an https URL such as "
                    "https://<resource-name>.cognitiveservices.azure.com/ "
                    f"(got {self.azure_docintel_endpoint!r})."
                )


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_runtime()
    return settings
