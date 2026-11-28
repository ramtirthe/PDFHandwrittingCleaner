"""Runs render → detect → clean → rebuild for each page of a PDF."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import pymupdf
import numpy as np
import structlog
from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.models.schemas import JobResult, PageStats
from app.services.cleaner import Inpainter, build_mask, mask_coverage_pct
from app.services.detector import (
    HandwritingDetector,
    Image,
    NonRetryableDetectionError,
    Polygon,
)
from app.services.storage import StorageService, page_key

log = structlog.get_logger(__name__)

ProgressCallback = Callable[[int, int], None]


class PdfProcessingError(Exception):
    pass


class PageProcessingError(PdfProcessingError):
    def __init__(self, page_number: int, message: str) -> None:
        self.page_number = page_number
        super().__init__(f"Page {page_number}: {message}")


def render_page(page: pymupdf.Page, dpi: int) -> Image:
    """Render a page to an RGB uint8 array (H x W x 3)."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return np.ascontiguousarray(arr[:, :, :3])


def encode_png(image: Image) -> bytes:
    ok, buf = cv2.imencode(
        ".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )
    if not ok:
        raise PdfProcessingError("PNG encoding failed")
    return buf.tobytes()


class PdfProcessor:
    def __init__(
        self,
        detector: HandwritingDetector,
        inpainter: Inpainter,
        storage: StorageService,
        *,
        dpi: int = 300,
        dilate_iterations: int = 2,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        self.detector = detector
        self.inpainter = inpainter
        self.storage = storage
        self.dpi = dpi
        self.dilate_iterations = dilate_iterations
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def _detect_with_retry(
        self, image: Image, page_number: int
    ) -> tuple[list[Polygon], Image | None]:
        attempts = self.max_retries + 1

        def _log_retry(state: object) -> None:
            attempt = getattr(state, "attempt_number", "?")
            log.warning("detection_retry", attempt=attempt, max_attempts=attempts)

        retrying = Retrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=self.retry_backoff_seconds, max=30),
            retry=retry_if_exception(lambda e: not isinstance(e, NonRetryableDetectionError)),
            before_sleep=_log_retry,
            reraise=False,
        )
        try:
            return retrying(self.detector.detect_with_protection, image)
        except RetryError as exc:
            cause = exc.last_attempt.exception()
            raise PageProcessingError(
                page_number,
                f"handwriting detection failed after {attempts} attempts: {cause}",
            ) from cause
        except NonRetryableDetectionError as exc:
            raise PageProcessingError(page_number, f"handwriting detection failed: {exc}") from exc

    def _process_page(
        self, job_id: str, src_page: pymupdf.Page, out_doc: pymupdf.Document, page_number: int
    ) -> PageStats:
        started = time.perf_counter()
        has_text_layer = bool(src_page.get_text("text").strip())
        if has_text_layer:
            # v1 handles digital and scanned pages the same way; record it for later.
            log.info("digital_text_layer_detected")

        image = render_page(src_page, self.dpi)
        polygons, protected = self._detect_with_retry(image, page_number)
        mask = build_mask(image.shape, polygons, dilate_iterations=self.dilate_iterations)
        if protected is not None:
            mask[protected > 0] = 0  # printed text and rules the detector said to keep
        cleaned = self.inpainter.inpaint(image, mask)

        png = encode_png(cleaned)
        self.storage.put_bytes(page_key(job_id, page_number), png)

        rect = src_page.rect
        out_page = out_doc.new_page(width=rect.width, height=rect.height)
        out_page.insert_image(out_page.rect, stream=png, keep_proportion=False)

        stats = PageStats(
            page_number=page_number,
            polygons=len(polygons),
            masked_area_pct=round(mask_coverage_pct(mask), 3),
            has_text_layer=has_text_layer,
            seconds=round(time.perf_counter() - started, 3),
        )
        log.info(
            "page_processed",
            spans_found=stats.polygons,
            masked_area_pct=stats.masked_area_pct,
            width_px=image.shape[1],
            height_px=image.shape[0],
            seconds=stats.seconds,
        )
        return stats

    def process(
        self,
        job_id: str,
        source_key: str,
        output_key: str,
        on_progress: ProgressCallback | None = None,
    ) -> JobResult:
        pdf_bytes = self.storage.get_bytes(source_key)
        try:
            src = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            raise PdfProcessingError(f"Could not open PDF: {exc}") from exc

        out = pymupdf.open()
        try:
            total = src.page_count
            if total == 0:
                raise PdfProcessingError("PDF has no pages")
            log.info(
                "pdf_processing_started",
                total_pages=total,
                detector=self.detector.name,
                inpainter=self.inpainter.name,
                dpi=self.dpi,
            )
            if on_progress:
                on_progress(0, total)

            pages: list[PageStats] = []
            for index in range(total):
                page_number = index + 1
                with structlog.contextvars.bound_contextvars(page=page_number):
                    try:
                        pages.append(self._process_page(job_id, src[index], out, page_number))
                    except PageProcessingError:
                        raise
                    except Exception as exc:
                        raise PageProcessingError(page_number, str(exc)) from exc
                if on_progress:
                    on_progress(page_number, total)

            out_bytes = out.tobytes(garbage=3, deflate=True)
        finally:
            out.close()
            src.close()

        self.storage.put_bytes(output_key, out_bytes)
        log.info(
            "pdf_processing_finished",
            total_pages=total,
            total_polygons=sum(p.polygons for p in pages),
            mean_masked_area_pct=round(sum(p.masked_area_pct for p in pages) / total, 3),
        )
        return JobResult(job_id=job_id, total_pages=total, output_key=output_key, pages=pages)
