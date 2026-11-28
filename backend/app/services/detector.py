"""Pluggable handwriting detectors.

Every detector takes an RGB page image (H x W x 3, uint8) and returns polygons in that
image's pixel coordinates.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import httpx
import numpy as np
import structlog
from numpy.typing import NDArray

from app.config import DetectorBackend, Settings

if TYPE_CHECKING:
    from azure.ai.documentintelligence.models import AnalyzeResult

Point = tuple[float, float]
Polygon = list[Point]
Image = NDArray[np.uint8]

log = structlog.get_logger(__name__)

# Free tier (F0) rejects payloads over 4 MB. Above that size we send a high-quality JPEG
# instead of PNG. It is used for detection only; inpainting always works on the lossless render.
AZURE_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
AZURE_HEALTH_API_VERSION = "2024-11-30"


class DetectionError(Exception):
    """A detection attempt failed. The caller may retry it."""


class NonRetryableDetectionError(DetectionError):
    """A failure that retrying cannot fix (bad credentials, bad request)."""


@dataclass
class PageWords:
    """Word polygons from a text detector, split by handwritten vs printed."""

    handwritten: list[Polygon] = field(default_factory=list)
    printed: list[Polygon] = field(default_factory=list)
    # Recognised text of each printed word, parallel to ``printed`` (may be empty).
    printed_text: list[str] = field(default_factory=list)


class HandwritingDetector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, page_image: Image) -> list[Polygon]: ...

    def detect_with_protection(self, page_image: Image) -> tuple[list[Polygon], Image | None]:
        """Polygons to clean, plus an optional mask of pixels that must never change.

        The processor clears protected pixels from the final (dilated) mask, so printed
        text next to handwriting is not touched. The default protects nothing.
        """
        return self.detect(page_image), None

    def check_health(self) -> tuple[bool, str]:
        return True, "ok"


# --------------------------------------------------------------------------- Azure


class AzureDocIntelDetector(HandwritingDetector):
    """Handwriting detection with Azure AI Document Intelligence (prebuilt-read / -layout).

    The v4 API (SDK ``azure-ai-documentintelligence`` 1.x) reports handwriting as
    ``result.styles[*]`` with ``is_handwritten=True`` and a list of character spans. This is
    the GA replacement for the older ``appearance.style.name == "handwriting"`` field. Each
    word whose span overlaps a handwritten span is masked using its polygon.
    """

    name = "azure"

    def __init__(self, endpoint: str, key: str, model_id: str = "prebuilt-read") -> None:
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.core.credentials import AzureKeyCredential

        self._endpoint = endpoint.rstrip("/")
        self._key = key
        self._model_id = model_id
        self._client = DocumentIntelligenceClient(endpoint, AzureKeyCredential(key))

    @staticmethod
    def _encode(page_image: Image) -> bytes:
        bgr = cv2.cvtColor(page_image, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if ok and buf.nbytes <= AZURE_MAX_PAYLOAD_BYTES:
            return buf.tobytes()
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise DetectionError("Failed to encode page image for Azure")
        return buf.tobytes()

    def detect(self, page_image: Image) -> list[Polygon]:
        return self.analyze(page_image).handwritten

    def analyze(self, page_image: Image) -> PageWords:
        """Handwritten and printed word polygons, in page_image pixel coordinates."""
        from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
        from azure.core.exceptions import (
            AzureError,
            ClientAuthenticationError,
            HttpResponseError,
        )

        height, width = page_image.shape[:2]
        payload = self._encode(page_image)
        try:
            poller = self._client.begin_analyze_document(
                self._model_id, AnalyzeDocumentRequest(bytes_source=payload)
            )
            result = poller.result()
        except ClientAuthenticationError as exc:
            raise NonRetryableDetectionError(f"Azure authentication failed: {exc}") from exc
        except HttpResponseError as exc:
            if exc.status_code in (400, 401, 403, 404):
                raise NonRetryableDetectionError(
                    f"Azure rejected the request ({exc.status_code}): {exc.message}"
                ) from exc
            raise DetectionError(f"Azure request failed ({exc.status_code}): {exc}") from exc
        except AzureError as exc:
            raise DetectionError(f"Azure request failed: {exc}") from exc

        return self.words_from_result(result, width, height)

    @staticmethod
    def polygons_from_result(
        result: AnalyzeResult, image_width: int, image_height: int
    ) -> list[Polygon]:
        return AzureDocIntelDetector.words_from_result(
            result, image_width, image_height
        ).handwritten

    @staticmethod
    def words_from_result(result: AnalyzeResult, image_width: int, image_height: int) -> PageWords:
        intervals: list[tuple[int, int]] = []
        for style in result.styles or []:
            if style.is_handwritten:
                intervals.extend((s.offset, s.offset + s.length) for s in style.spans)

        if not result.pages:
            log.info("azure_detection", handwritten_spans=len(intervals), handwritten_words=0)
            return PageWords()

        page = result.pages[0]
        if not page.width or not page.height:
            raise DetectionError("Azure response is missing page dimensions")
        # Page units are "pixel" for image input or "inch" for PDF input. Scaling by the ratio
        # of image size to page size maps both onto the render's pixel grid (300 DPI).
        sx = image_width / page.width
        sy = image_height / page.height

        words = PageWords()
        for word in page.words or []:
            if not word.polygon or len(word.polygon) < 6:
                continue
            start, end = word.span.offset, word.span.offset + word.span.length
            xs, ys = word.polygon[0::2], word.polygon[1::2]
            polygon = [(x * sx, y * sy) for x, y in zip(xs, ys)]
            if any(start < i_end and i_start < end for i_start, i_end in intervals):
                words.handwritten.append(polygon)
            else:
                words.printed.append(polygon)
                words.printed_text.append(word.content or "")

        log.info(
            "azure_detection",
            handwritten_spans=len(intervals),
            handwritten_words=len(words.handwritten),
            printed_words=len(words.printed),
            page_unit=page.unit,
        )
        return words

    def check_health(self) -> tuple[bool, str]:
        url = f"{self._endpoint}/documentintelligence/info"
        try:
            resp = httpx.get(
                url,
                params={"api-version": AZURE_HEALTH_API_VERSION},
                headers={"Ocp-Apim-Subscription-Key": self._key},
                timeout=5.0,
            )
        except httpx.HTTPError as exc:
            return False, f"unreachable: {exc}"
        if resp.status_code == 200:
            return True, "ok"
        if resp.status_code in (401, 403):
            return False, f"invalid credentials (HTTP {resp.status_code})"
        return False, f"HTTP {resp.status_code}"


# --------------------------------------------------------------------------- OpenCV


class OpenCVHeuristicDetector(HandwritingDetector):
    """A detector that needs no credentials. It combines two passes.

    1. Shape pass (pen scribbles). Printed glyphs are small, dense connected components of
       similar height. Scribbles produce components much taller than a typical glyph and
       sparse (thin strokes over a large bounding box). Ruled lines are removed first, so
       table borders are not flagged.
    2. Tone pass (pencil). Print is near-black, while pencil and light pen are mid-grey.
       After the page lighting is evened out, mid-tone strokes that are not right next to
       dark print are flagged. Pencil drawn directly over print is left alone, to protect
       the print.

    Flagged pixels become small square tiles that follow the strokes, so printed text
    inside a scribble's bounding box is not masked. Intended for development and offline
    use; Azure is more accurate, especially for dark pen.
    """

    name = "opencv"

    def __init__(
        self,
        min_height_ratio: float = 2.0,
        max_fill_ratio: float = 0.18,
        min_component_area: int = 60,
        large_component_page_ratio: float = 0.03,
        tile_size: int = 12,
        line_kernel_ratio: float = 0.04,
        max_attached_rule_ratio: float = 0.1,
        max_straight_ratio: float = 0.5,
        tone_detection: bool = True,
        print_max_gray: int = 100,
        pencil_max_gray: int = 225,
        print_guard_px: int = 3,
        tone_min_area: int = 40,
        tone_tile_size: int = 4,
        halo_px: int = 3,
        border_margin_ratio: float = 0.015,
    ) -> None:
        self.min_height_ratio = min_height_ratio
        self.max_fill_ratio = max_fill_ratio
        self.min_component_area = min_component_area
        self.large_component_page_ratio = large_component_page_ratio
        self.tile_size = tile_size
        self.line_kernel_ratio = line_kernel_ratio
        self.max_attached_rule_ratio = max_attached_rule_ratio
        self.max_straight_ratio = max_straight_ratio
        self.tone_detection = tone_detection
        self.print_max_gray = print_max_gray
        self.pencil_max_gray = pencil_max_gray
        self.print_guard_px = print_guard_px
        self.tone_min_area = tone_min_area
        self.tone_tile_size = tone_tile_size
        self.halo_px = halo_px
        self.border_margin_ratio = border_margin_ratio

    @staticmethod
    def _gray(page_image: Image) -> Image:
        if page_image.ndim == 3:
            return np.asarray(cv2.cvtColor(page_image, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        return page_image

    def _tone_mask(self, page_image: Image) -> Image:
        """Mid-tone (pencil / light pen) strokes that are not part of dark print."""
        gray = self._gray(page_image)
        h, w = gray.shape[:2]
        # Even out scan shadows and paper tint: divide by a background estimate made by
        # closing away every stroke thinner than the kernel.
        k = max(15, int(max(h, w) * 0.0125)) | 1
        background = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        )
        norm = np.asarray(cv2.divide(gray, background, scale=255), dtype=np.uint8)

        dark = (norm < self.print_max_gray).astype(np.uint8)
        # Ruled lines and table borders are often scanned grey, like pencil. Treat long
        # straight runs of any ink as print, so they are protected too.
        ink = (norm < self.pencil_max_gray).astype(np.uint8)
        run = max(15, int(max(h, w) * self.line_kernel_ratio))
        rules = cv2.bitwise_or(
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, run), dtype=np.uint8)),
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((run, 1), dtype=np.uint8)),
        )
        protected = cv2.bitwise_or(dark, np.asarray(rules, dtype=np.uint8))
        guard = 2 * self.print_guard_px + 1
        near_print = cv2.dilate(protected, np.ones((guard, guard), dtype=np.uint8)) > 0
        mid = ((norm >= self.print_max_gray) & (norm < self.pencil_max_gray) & ~near_print).astype(
            np.uint8
        ) * 255
        # Remove paper grain, then drop tiny specks.
        mid = np.asarray(
            cv2.morphologyEx(mid, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8)), dtype=np.uint8
        )
        m = int(min(h, w) * self.border_margin_ratio)
        if m > 0:  # scanner edges and shadows at the page border
            mid[:m, :] = 0
            mid[-m:, :] = 0
            mid[:, :m] = 0
            mid[:, -m:] = 0

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mid, connectivity=8)
        if count <= 1:
            return np.zeros_like(mid)
        areas = np.asarray(stats, dtype=np.int64)[:, cv2.CC_STAT_AREA]
        keep = areas >= self.tone_min_area
        keep[0] = False
        strokes = np.asarray(keep[np.asarray(labels)], dtype=np.uint8) * 255
        # Grow over the faint graphite halo around each stroke, but never onto protected ink.
        if self.halo_px > 0:
            k = 2 * self.halo_px + 1
            strokes = np.asarray(
                cv2.dilate(strokes, np.ones((k, k), dtype=np.uint8)), dtype=np.uint8
            )
            protected_core = cv2.dilate(protected, np.ones((3, 3), dtype=np.uint8)) > 0
            strokes[protected_core] = 0
        return strokes

    def _split_ink(self, page_image: Image) -> tuple[Image, Image]:
        """Return (ink without ruled lines, ruled-line pixels)."""
        gray = self._gray(page_image)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        h, w = binary.shape[:2]
        h_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(15, int(w * self.line_kernel_ratio)), 1)
        )
        v_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(15, int(h * self.line_kernel_ratio)))
        )
        rules = cv2.bitwise_or(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel),
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel),
        )
        return np.asarray(cv2.subtract(binary, rules), dtype=np.uint8), np.asarray(
            rules, dtype=np.uint8
        )

    def _attached_rule_fragments(self, rules: Image, flagged: Image) -> Image:
        """Return short straight segments that touch flagged handwriting.

        A straight stretch of a pen stroke looks like a ruled line, so the rule filter
        removes it. Fragments shorter than max_attached_rule_ratio of the page that touch a
        flagged stroke are put back. Long table borders are left alone.
        """
        out = np.zeros_like(rules)
        if not rules.any() or not flagged.any():
            return out
        h, w = rules.shape[:2]
        max_len = max(h, w) * self.max_attached_rule_ratio
        touching = cv2.dilate(flagged, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(rules, connectivity=8)
        labels_arr = np.asarray(labels)
        stats_arr = np.asarray(stats, dtype=np.int64)
        for i in range(1, count):
            x, y, cw, ch = (int(v) for v in stats_arr[i, :4])
            if max(cw, ch) > max_len:
                continue
            component = labels_arr[y : y + ch, x : x + cw] == i
            if (component & touching[y : y + ch, x : x + cw]).any():
                out[y : y + ch, x : x + cw][component] = 255
        return out

    @staticmethod
    def _tiles(strokes: NDArray[np.bool_], t: int) -> list[Polygon]:
        """Cover stroke pixels with t x t squares (vectorised over the whole page)."""
        h, w = strokes.shape
        padded = np.zeros((-(-h // t) * t, -(-w // t) * t), dtype=bool)
        padded[:h, :w] = strokes
        occupied = padded.reshape(padded.shape[0] // t, t, padded.shape[1] // t, t).any(axis=(1, 3))
        polygons: list[Polygon] = []
        for row, col in zip(*np.nonzero(occupied)):
            x0, y0 = float(col * t), float(row * t)
            x1, y1 = float(min(x0 + t, w)), float(min(y0 + t, h))
            polygons.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        return polygons

    def _shape_mask(self, page_image: Image) -> tuple[Image, int, int]:
        """Large, sparse pen scribbles. Returns (mask, components, flagged components)."""
        ink, rules = self._split_ink(page_image)
        handwriting = np.zeros_like(ink)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if count <= 1:
            return handwriting, 0, 0

        stats_arr = np.asarray(stats, dtype=np.int64)
        heights = stats_arr[1:, cv2.CC_STAT_HEIGHT]
        areas = stats_arr[1:, cv2.CC_STAT_AREA]
        candidates = heights[areas >= self.min_component_area]
        if candidates.size == 0:
            return handwriting, count - 1, 0
        median_h = float(np.median(candidates))
        large_h = ink.shape[0] * self.large_component_page_ratio

        # Pixels on short straight horizontal/vertical runs. Box and table-cell borders are
        # made almost entirely of these; curved pen scribbles are not.
        run = max(15, int(median_h * 1.5))
        straight = (
            cv2.bitwise_or(
                cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, run), dtype=np.uint8)),
                cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((run, 1), dtype=np.uint8)),
            )
            > 0
        )

        labels_arr = np.asarray(labels)
        flagged = 0
        for i in range(1, count):
            x, y, cw, ch, area = (int(v) for v in stats_arr[i, :5])
            if area < self.min_component_area:
                continue
            fill = area / float(cw * ch)
            tall = ch > median_h * self.min_height_ratio or ch > large_h
            if tall and fill < self.max_fill_ratio:
                component = labels_arr[y : y + ch, x : x + cw] == i
                if straight[y : y + ch, x : x + cw][component].mean() > self.max_straight_ratio:
                    continue  # a box or table cell, not a scribble
                flagged += 1
                handwriting[y : y + ch, x : x + cw][component] = 255

        if flagged:
            handwriting = np.asarray(
                cv2.bitwise_or(handwriting, self._attached_rule_fragments(rules, handwriting)),
                dtype=np.uint8,
            )
        return handwriting, count - 1, flagged

    def detect(self, page_image: Image) -> list[Polygon]:
        shape, components, flagged = self._shape_mask(page_image)
        polygons = self._tiles(shape > 0, self.tile_size) if flagged else []

        tone_polygons: list[Polygon] = []
        if self.tone_detection:
            tone = self._tone_mask(page_image)
            tone[shape > 0] = 0  # already covered by the shape pass
            tone_polygons = self._tiles(tone > 0, self.tone_tile_size)

        log.info(
            "opencv_detection",
            components=components,
            flagged_scribbles=flagged,
            scribble_polygons=len(polygons),
            pencil_polygons=len(tone_polygons),
        )
        return polygons + tone_polygons


# --------------------------------------------------------------------------- Hybrid


_ANSWER_TEXT = re.compile(r"^(?!\([a-zA-Z0-9]{1,3}\)$).*[0-9£$€%]")


def _is_answer_text(text: str) -> bool:
    """True for numbers and amounts ("25", "4kg", "£4.20", "15%"), not "(a)" or words."""
    return bool(_ANSWER_TEXT.match(text.strip()))


def _fill_polygons(shape: tuple[int, int], polygons: list[Polygon], grow_px: int) -> Image:
    mask = np.zeros(shape, dtype=np.uint8)
    contours = [
        np.round(np.asarray(p, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
        for p in polygons
        if len(p) >= 3
    ]
    if contours:
        cv2.fillPoly(mask, contours, (255,))
    if grow_px > 0 and mask.any():
        k = 2 * grow_px + 1
        mask = np.asarray(cv2.dilate(mask, np.ones((k, k), dtype=np.uint8)), dtype=np.uint8)
    return mask


def _polygon_crop(
    shape: tuple[int, int], polygon: Polygon
) -> tuple[slice, slice, NDArray[np.bool_]]:
    """Bounding-box slices of a polygon and its filled mask inside that box."""
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1 = min(int(pts[:, 0].max()) + 1, shape[1])
    y1 = min(int(pts[:, 1].max()) + 1, shape[0])
    local = np.zeros((max(1, y1 - int(y0)), max(1, x1 - int(x0))), dtype=np.uint8)
    cv2.fillPoly(local, [(pts - [x0, y0]).reshape(-1, 1, 2)], (255,))
    return slice(int(y0), y1), slice(int(x0), x1), local > 0


class HybridDetector(HandwritingDetector):
    """Azure for text understanding, plus OpenCV for every stroke that belongs to it.

    Azure finds handwritten words reliably, but only words: division brackets, working-out
    lines, sketches and crossings-out are not text. It also tells us exactly where the
    printed words are. This detector:

    1. masks every Azure handwritten word box;
    2. adds ink strokes running out of those boxes (brackets, carries, underlines), up to
       ``grow_band_ratio`` of the page away;
    3. adds pencil-tone strokes (OpenCV tone pass) within ``near_ratio`` of handwriting;
    4. removes pencil circles drawn around printed answer options (A, B, C...);
    5. protects Azure's printed-word boxes and dark ruled or dotted lines. Those pixels
       never change, even inside a handwriting box. (Where a pencil circle crosses a
       printed letter, that small piece of the circle is kept.)

    Azure's word types are corrected first for two common misreads (see _split_words).
    """

    name = "hybrid"

    def __init__(
        self,
        azure: AzureDocIntelDetector,
        opencv: OpenCVHeuristicDetector | None = None,
        handwriting_pad_px: int = 4,
        printed_pad_px: int = 2,
        printed_pad_ratio: float = 0.15,
        ink_max_gray: int = 225,
        dark_max_gray: int = 110,
        near_ratio: float = 0.05,
        grow_band_ratio: float = 0.015,
        reclassify_dark_fraction: float = 0.05,
        reclassify_min_ink_px: int = 300,
        print_like_dark_fraction: float = 0.4,
        print_like_height_ratio: float = 1.8,
        circle_detection: bool = True,
        circle_min_sectors: int = 8,
        answer_zone_detection: bool = True,
        answer_line_min_page_ratio: float = 0.06,
    ) -> None:
        self.azure = azure
        self.opencv = opencv or OpenCVHeuristicDetector()
        self.handwriting_pad_px = handwriting_pad_px
        self.printed_pad_px = printed_pad_px
        self.printed_pad_ratio = printed_pad_ratio
        self.ink_max_gray = ink_max_gray
        self.dark_max_gray = dark_max_gray
        self.near_ratio = near_ratio
        self.grow_band_ratio = grow_band_ratio
        self.reclassify_dark_fraction = reclassify_dark_fraction
        self.reclassify_min_ink_px = reclassify_min_ink_px
        self.print_like_dark_fraction = print_like_dark_fraction
        self.print_like_height_ratio = print_like_height_ratio
        self.circle_detection = circle_detection
        self.circle_min_sectors = circle_min_sectors
        self.answer_zone_detection = answer_zone_detection
        self.answer_line_min_page_ratio = answer_line_min_page_ratio

    def check_health(self) -> tuple[bool, str]:
        return self.azure.check_health()

    def detect(self, page_image: Image) -> list[Polygon]:
        return self.detect_with_protection(page_image)[0]

    @staticmethod
    def _normalized_gray(page_image: Image) -> Image:
        gray = OpenCVHeuristicDetector._gray(page_image)
        k = max(15, int(max(gray.shape[:2]) * 0.0125)) | 1
        background = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        )
        return np.asarray(cv2.divide(gray, background, scale=255), dtype=np.uint8)

    def _dark_rules(self, norm: Image) -> Image:
        """Dark ruled lines, table borders and dotted answer lines (printed)."""
        h, w = norm.shape[:2]
        dark = (norm < self.dark_max_gray).astype(np.uint8)
        # Find line-shaped runs in all ink, pencil included: handwriting written across a
        # dotted line must not split it into pieces too short to count as a line. Only the
        # dark (printed) pixels on those lines are protected; the pencil on top is not.
        ink = (norm < self.ink_max_gray).astype(np.uint8)
        run = max(15, int(max(h, w) * self.opencv.line_kernel_ratio))
        # Close small horizontal gaps first, so dotted answer lines become solid runs.
        joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 9), dtype=np.uint8))
        rules = cv2.bitwise_or(
            cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, run), dtype=np.uint8)),
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((run, 1), dtype=np.uint8)),
        )
        rules = cv2.dilate(rules, np.ones((3, 3), dtype=np.uint8))
        return np.asarray(cv2.bitwise_and(rules, dark), dtype=np.uint8)

    @staticmethod
    def _bbox(polygon: Polygon) -> tuple[float, float, float, float]:
        arr = np.asarray(polygon, dtype=np.float64)
        return (
            float(arr[:, 0].min()),
            float(arr[:, 1].min()),
            float(arr[:, 0].max()),
            float(arr[:, 1].max()),
        )

    def _ink_stats(self, norm: Image, polygon: Polygon) -> tuple[int, float]:
        """(ink pixel count, fraction of that ink which is dark) inside a word polygon."""
        ys, xs, inside = _polygon_crop(norm.shape[:2], polygon)
        values = norm[ys, xs][inside]
        ink = int(np.count_nonzero(values < self.ink_max_gray))
        dark = int(np.count_nonzero(values < self.dark_max_gray))
        return ink, dark / max(ink, 1)

    @staticmethod
    def _zone_fraction(zones: Image, box: tuple[float, float, float, float]) -> float:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        region = zones[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
        return float(np.count_nonzero(region)) / max(1, region.size)

    def _split_words(
        self, words: PageWords, norm: Image, zones: Image, word_h: float
    ) -> tuple[list[Polygon], list[Polygon]]:
        """Decide which words are handwriting, correcting Azure with page layout.

        Azure's word type is wrong surprisingly often on photographed worksheets: dark pen
        answers read as print, printed labels read as handwriting, and a label merged with
        the answer next to it into one word ("£42" + "£2.10" -> "£4252.10"). Answer lines
        are a far stronger signal, so:

        * A printed word lying over an answer line is handwriting if its text is a number
          or amount ("25", "4kg", "£4.20"). Words and "(a)"-style labels stay print, so
          question text that happens to sit above a line is kept.
        * A handwritten word that overlaps an answer zone stays handwriting (the caller
          clips it to the zone, so a merged-in label outside the zone is kept).
        * Outside answer zones: a "printed" word with almost no dark ink, next to dark
          print, is pencil; a "handwritten" word that is as dark as print, sits on a
          printed line and is print height is print (e.g. a circled option "D. 27").
        """
        printed_boxes = [self._bbox(p) for p in words.printed]
        texts = words.printed_text if len(words.printed_text) == len(words.printed) else []
        in_zone = [self._zone_fraction(zones, b) >= 0.6 for b in printed_boxes]

        def line_neighbours(
            box: tuple[float, float, float, float],
            gap: float,
            boxes: list[tuple[float, float, float, float]],
        ) -> list[int]:
            x0, y0, x1, y1 = box
            out = []
            for j, other in enumerate(boxes):
                if other == box:
                    continue
                overlap = min(y1, other[3]) - max(y0, other[1])
                if overlap <= 0.5 * min(y1 - y0, other[3] - other[1]):
                    continue
                if min(abs(other[0] - x1), abs(x0 - other[2])) < gap:
                    out.append(j)
            return out

        handwritten: list[Polygon] = []
        printed: list[Polygon] = []
        for i, polygon in enumerate(words.printed):
            box = printed_boxes[i]
            if in_zone[i]:
                if texts:
                    # Answers are numbers and amounts; question text and "(a)" labels aren't.
                    # A number followed by a printed word ("a class of 36 were absent") is
                    # part of the question, not an answer.
                    x1 = box[2]
                    followed_by_word = any(
                        printed_boxes[j][0] >= x1 - 0.2 * word_h
                        and not _is_answer_text(texts[j])
                        and texts[j].strip(".,;:!?()") != ""
                        for j in line_neighbours(box, 0.8 * word_h, printed_boxes)
                    )
                    if _is_answer_text(texts[i]) and not followed_by_word:
                        handwritten.append(polygon)
                        continue
                elif not [
                    j for j in line_neighbours(box, 0.6 * word_h, printed_boxes) if not in_zone[j]
                ]:
                    handwritten.append(polygon)
                    continue
            else:
                ink, dark_fraction = self._ink_stats(norm, polygon)
                if (
                    ink >= self.reclassify_min_ink_px
                    and dark_fraction < self.reclassify_dark_fraction
                ):
                    neighbours = line_neighbours(box, 3 * word_h, printed_boxes)
                    dark_neighbour = any(
                        self._ink_stats(norm, words.printed[j])[1] >= 0.3 for j in neighbours
                    )
                    if dark_neighbour:  # pencil after a printed sentence, not a watermark
                        handwritten.append(polygon)
                        continue
            printed.append(polygon)

        all_boxes = printed_boxes + [self._bbox(p) for p in words.handwritten]
        # Words that carry print to their right: printed words, plus handwritten words that
        # reach an answer line (Azure merges the printed label into the answer there).
        anchors = list(printed_boxes) + [
            self._bbox(p)
            for p in words.handwritten
            if self._zone_fraction(zones, self._bbox(p)) > 0
        ]
        pending = [p for p in words.handwritten]
        flipped = True
        while flipped:  # repeat: "D." becomes print once "27" after it has
            flipped = False
            still: list[Polygon] = []
            for polygon in pending:
                if self._looks_like_misread_print(
                    polygon, norm, zones, word_h, all_boxes, anchors, line_neighbours
                ):
                    printed.append(polygon)
                    anchors.append(self._bbox(polygon))
                    flipped = True
                else:
                    still.append(polygon)
            pending = still
        handwritten.extend(pending)
        return handwritten, printed

    def _looks_like_misread_print(
        self,
        polygon: Polygon,
        norm: Image,
        zones: Image,
        word_h: float,
        all_boxes: list[tuple[float, float, float, float]],
        anchors: list[tuple[float, float, float, float]],
        line_neighbours: Callable[..., list[int]],
    ) -> bool:
        """A "handwritten" word that is really print: as dark as print, print height, on
        a text line, not over an answer line, and followed by more print on its line."""
        box = self._bbox(polygon)
        if self._zone_fraction(zones, box) > 0.0:
            return False
        x0, y0, x1, y1 = box
        on_line = [all_boxes[j] for j in line_neighbours(box, 3 * word_h, all_boxes)]
        after = [
            j
            for j in line_neighbours(box, 3 * word_h, anchors)
            if anchors[j][0] >= x1 - 0.2 * word_h
        ]
        if not on_line or not after:
            return False
        line_height = float(np.median([b[3] - b[1] for b in on_line]))
        _, dark_fraction = self._ink_stats(norm, polygon)
        return (
            dark_fraction >= self.print_like_dark_fraction
            and (y1 - y0) <= self.print_like_height_ratio * line_height
        )

    def _answer_zones(
        self, norm: Image, word_h: float, printed: list[Polygon] | None = None
    ) -> tuple[Image, Image]:
        """Areas where students write answers: just above standalone answer lines.

        Returns (core, zones). ``core`` is exactly the line's span and decides which words
        are answers. ``zones`` adds a small margin either side (answers overflow) and is
        used to remove ink; it never touches protected printed words.

        An answer line is a thin horizontal dark rule (solid or dotted), between 6% and 45%
        of the page wide, that no vertical line touches and that doesn't run through printed
        words. Table borders touch the
        table's vertical lines and are excluded. Zones reach from 1.9 letter heights above
        the line to just below it (descenders).
        """
        h, w = norm.shape[:2]
        zones = np.zeros((h, w), dtype=np.uint8)
        core = np.zeros((h, w), dtype=np.uint8)
        dark = (norm < self.dark_max_gray).astype(np.uint8)
        joined = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 9), dtype=np.uint8))
        # Answer lines are long: at least 2.5 letter heights and 6% of the page width.
        # Diagram edges (hexagon sides) and the flat bottom of a pencil circle are shorter.
        min_len = max(15, int(2.5 * word_h), int(self.answer_line_min_page_ratio * w))
        horizontal = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, min_len), dtype=np.uint8))
        vertical_lines = cv2.morphologyEx(
            dark, cv2.MORPH_OPEN, np.ones((max(9, int(1.5 * word_h)), 1), dtype=np.uint8)
        )
        vertical = cv2.dilate(vertical_lines, np.ones((7, 7), dtype=np.uint8)) > 0
        # Short dividers of a table with rows about one letter tall.
        dividers = cv2.morphologyEx(
            dark, cv2.MORPH_OPEN, np.ones((max(7, int(0.8 * word_h)), 1), dtype=np.uint8)
        )
        dividers = cv2.dilate(dividers, np.ones((5, 5), dtype=np.uint8))
        # Every horizontal run of ink (faded print included), to spot long broken borders.
        ink = (norm < self.ink_max_gray).astype(np.uint8)
        ink_joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 9), dtype=np.uint8))
        ink_rows = cv2.morphologyEx(
            ink_joined, cv2.MORPH_OPEN, np.ones((1, min_len), dtype=np.uint8)
        )
        # On a slightly rotated scan a long border breaks into short level pieces. Join
        # collinear pieces (small vertical step, gaps under a letter height) into whole
        # lines first, so a table border can't pass as a short standalone answer line.
        # The body of printed words (top 75% of each outline): a candidate line running
        # through it is merged letters of small print, not a line under the text.
        text_body = np.zeros((h, w), dtype=bool)
        for polygon in printed or []:
            x0, y0, x1, y1 = (int(round(v)) for v in self._bbox(polygon))
            text_body[max(0, y0) : max(0, y1 - int(0.25 * (y1 - y0))), max(0, x0) : x1] = True
        join_w = max(3, int(word_h)) | 1
        grouped = cv2.dilate(horizontal, np.ones((7, join_w), dtype=np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        labels_arr = np.asarray(labels)
        stats_arr = np.asarray(stats, dtype=np.int64)
        for i in range(1, count):
            gx, gy, gw, gh = (int(v) for v in stats_arr[i, :4])
            group = labels_arr[gy : gy + gh, gx : gx + gw] == i
            line = group & (horizontal[gy : gy + gh, gx : gx + gw] > 0)
            ys, xs = np.nonzero(line)
            if xs.size == 0:
                continue
            x, x_end = gx + int(xs.min()), gx + int(xs.max()) + 1
            y, y_end = gy + int(ys.min()), gy + int(ys.max()) + 1
            cw = x_end - x
            # Answer lines are thin. Letters joined by the gap-closing (small print) make
            # bands about a letter tall, so anything thicker than a fifth of one isn't a line.
            thickness = int(np.max(np.count_nonzero(line, axis=0)))
            if cw < min_len or cw > 0.45 * w or thickness > max(4, 0.2 * word_h):
                continue
            if (group & vertical[gy : gy + gh, gx : gx + gw]).any():
                continue  # part of a table, box or diagram
            # Table rows stack: another line runs parallel within ~1.4 letter heights above
            # or below. Answer lines on a worksheet are spaced further apart.
            near = int(1.4 * word_h)
            gap = max(3, int(0.3 * word_h))
            above = horizontal[max(0, y - near) : max(0, y - gap), x:x_end]
            below = horizontal[min(h, y_end + gap) : min(h, y_end + near), x:x_end]
            if (above.size and above.any(axis=0).mean() > 0.5) or (
                below.size and below.any(axis=0).mean() > 0.5
            ):
                continue
            touching = (
                cv2.connectedComponents(
                    (group & (dividers[gy : gy + gh, gx : gx + gw] > 0)).astype(np.uint8)
                )[0]
                - 1
            )
            if touching >= 2:
                continue  # a table row crossed by cell dividers
            if text_body[gy : gy + gh, gx : gx + gw][line].mean() > 0.3:
                continue  # runs through printed words
            # A piece of a long border broken by faint scanning: line pieces on this row
            # span most of the page and fill most of that span.
            row_band = ink_rows[max(0, y - 8) : y_end + 8].any(axis=0)
            row_cols = np.nonzero(row_band)[0]
            span = int(row_cols[-1] - row_cols[0] + 1) if row_cols.size else 0
            if span > 0.6 * w and row_cols.size > 0.85 * span:
                continue
            zy0, zy1 = max(0, y - int(1.9 * word_h)), min(h, y_end + int(0.5 * word_h))
            core[zy0:zy1, x:x_end] = 255
            zx0, zx1 = max(0, x - int(0.2 * word_h)), min(w, x_end + int(0.5 * word_h))
            zones[zy0:zy1, zx0:zx1] = 255
        return core, zones

    def _option_circles(
        self, norm: Image, candidates: Image, printed: list[Polygon]
    ) -> tuple[Image, int]:
        """Pencil rings drawn around printed answer options ("B. 15", "C. 0.2").

        For each printed word, and each pair of neighbouring words on a line, look at the
        unprotected ink in an elliptical ring around it. If the ink covers most directions
        around the label (at least ``circle_min_sectors`` of 12) and the label's interior has
        no extra ink, it's a circled answer and the ring ink is removed. Testing each label
        on its own keeps neighbouring circles from merging into one shape.
        """
        out = np.zeros_like(candidates)
        if not printed or not candidates.any():
            return out, 0
        h, w = candidates.shape[:2]
        word_h = float(
            np.median([max(pt[1] for pt in p) - min(pt[1] for pt in p) for p in printed])
        )
        # Straight segments longer than two letter heights (table borders, arrows, rules)
        # are never part of a hand-drawn circle.
        run = max(15, int(2 * word_h))
        lines = cv2.bitwise_or(
            cv2.morphologyEx(candidates, cv2.MORPH_OPEN, np.ones((1, run), dtype=np.uint8)),
            cv2.morphologyEx(candidates, cv2.MORPH_OPEN, np.ones((run, 1), dtype=np.uint8)),
        )
        lines = cv2.dilate(lines, np.ones((5, 5), dtype=np.uint8))
        cand = np.asarray(cv2.subtract(candidates, lines), dtype=np.uint8) > 0

        boxes: list[tuple[float, float, float, float]] = []
        for p in printed:
            arr = np.asarray(p, dtype=np.float64)
            boxes.append(
                (
                    float(arr[:, 0].min()),
                    float(arr[:, 1].min()),
                    float(arr[:, 0].max()),
                    float(arr[:, 1].max()),
                )
            )
        # Pairs of neighbouring words on the same line ("C." + "0.2").
        by_x = sorted(boxes)
        pairs: list[tuple[float, float, float, float]] = []
        for i, b1 in enumerate(by_x):
            for b2 in by_x[i + 1 : i + 4]:
                overlap = min(b1[3], b2[3]) - max(b1[1], b2[1])
                gap = b2[0] - b1[2]
                if overlap > 0.5 * word_h and 0 <= gap < 1.0 * word_h:
                    pairs.append((b1[0], min(b1[1], b2[1]), b2[2], max(b1[3], b2[3])))
        margin = 0.5 * word_h
        found = 0
        for x0, y0, x1, y1 in boxes + pairs:
            if x1 - x0 > 8 * word_h or y1 - y0 > 2 * word_h:
                continue  # whole sentences are never circled
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            a, b = (x1 - x0) / 2 + margin, (y1 - y0) / 2 + margin
            wx0, wx1 = max(0, int(cx - 2.2 * a)), min(w, int(cx + 2.2 * a) + 1)
            wy0, wy1 = max(0, int(cy - 2.2 * b)), min(h, int(cy + 2.2 * b) + 1)
            ys, xs = np.nonzero(cand[wy0:wy1, wx0:wx1])
            if ys.size < 30:
                continue
            dx, dy = (xs + wx0 - cx) / a, (ys + wy0 - cy) / b
            r = np.hypot(dx, dy)
            ring = (r >= 0.6) & (r <= 1.8)
            if np.count_nonzero(r < 0.45) > 0.1 * max(1, int(np.count_nonzero(ring))):
                continue  # ink across the label itself: writing, not a circle
            if np.count_nonzero(ring) < 30:
                continue
            angles = np.arctan2(dy[ring], dx[ring])
            sectors = np.unique(((angles + np.pi) / (2 * np.pi) * 12).astype(int) % 12)
            if sectors.size < self.circle_min_sectors:
                continue
            keep = (r >= 0.5) & (r <= 2.0)
            out[ys[keep] + wy0, xs[keep] + wx0] = 255
            found += 1
        return self._drop_straight(out, word_h), found

    @staticmethod
    def _drop_straight(mask: Image, word_h: float) -> Image:
        """Remove straight pieces (printed diagram edges) from a circle mask.

        A hand-drawn circle is curved everywhere. A piece longer than a letter height whose
        pixels lie along a line (thin spread across its main axis) is a printed edge, such
        as a hexagon side next to an option label.
        """
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        labels_arr = np.asarray(labels)
        stats_arr = np.asarray(stats, dtype=np.int64)
        out = mask.copy()
        for i in range(1, count):
            x, y, cw, ch = (int(v) for v in stats_arr[i, :4])
            if max(cw, ch) < 0.8 * word_h:
                continue
            ys, xs = np.nonzero(labels_arr[y : y + ch, x : x + cw] == i)
            pts = np.column_stack((xs, ys)).astype(np.float64)
            pts -= pts.mean(axis=0)
            minor, major = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts.T)), 1e-9))
            if minor / major < 0.15:
                out[y : y + ch, x : x + cw][labels_arr[y : y + ch, x : x + cw] == i] = 0
        return out

    def detect_with_protection(self, page_image: Image) -> tuple[list[Polygon], Image | None]:
        words = self.azure.analyze(page_image)
        h, w = page_image.shape[:2]
        norm = self._normalized_gray(page_image)
        heights = [self._bbox(p)[3] - self._bbox(p)[1] for p in words.printed]
        word_h = float(np.median(heights)) if heights else max(h, w) * 0.012
        if self.answer_zone_detection:
            core, zones = self._answer_zones(norm, word_h, words.printed)
        else:
            core = zones = np.zeros((h, w), dtype=np.uint8)
        handwritten_polys, printed_polys = self._split_words(words, norm, core, word_h)

        handwriting = _fill_polygons((h, w), handwritten_polys, self.handwriting_pad_px)
        # A handwritten word that reaches into an answer zone is clipped to the zone, so a
        # printed label Azure merged into it ("£42" in "£4252.10") is not erased.
        if core.any():
            touching = [
                p for p in handwritten_polys if self._zone_fraction(core, self._bbox(p)) > 0
            ]
            for polygon in touching:
                # Keep the part outside the line only if it looks like print (a label Azure
                # merged in, "£42" in "£4252.10"); pencil overflow ("76%") goes with the rest.
                word = _fill_polygons((h, w), [polygon], self.handwriting_pad_px) > 0
                outside = word & (zones == 0)
                if not outside.any():
                    continue
                values = norm[outside]
                ink = values < self.ink_max_gray
                dark = int(np.count_nonzero(values < self.dark_max_gray)) / max(
                    1, int(np.count_nonzero(ink))
                )
                if dark >= self.print_like_dark_fraction:
                    handwriting[outside] = 0
        # Azure's word outlines are tight; on warped photos letters spill a few pixels past
        # them, so the protective margin scales with the letter size.
        printed_pad = max(self.printed_pad_px, int(round(self.printed_pad_ratio * word_h)))
        printed = _fill_polygons((h, w), printed_polys, printed_pad)
        # Protect whole printed-word boxes: some print is light grey (faded or coloured
        # text) and can't be told apart from pencil by tone.
        protect = np.asarray(cv2.bitwise_or(printed, self._dark_rules(norm)), dtype=np.uint8)
        unprotected = protect == 0

        # Strokes running out of a handwritten word (brackets, carries, underlines): ink
        # connected to a word box, but only within a short band around it. Whole connected
        # components would also swallow printed shapes that a pencil circle crosses.
        ink = ((norm < self.ink_max_gray) & unprotected).astype(np.uint8)
        grown = np.zeros_like(ink)
        if handwriting.any():
            band = max(3, int(max(h, w) * self.grow_band_ratio)) | 1
            within = cv2.dilate(handwriting, np.ones((band, band), dtype=np.uint8)) > 0
            local = (ink > 0) & within
            count, labels = cv2.connectedComponents(local.astype(np.uint8), connectivity=8)
            labels_arr = np.asarray(labels)
            keep = np.zeros(count, dtype=bool)
            keep[np.unique(labels_arr[(handwriting > 0) & local])] = True
            keep[0] = False
            grown = np.asarray(keep[labels_arr], dtype=np.uint8) * 255

        seeds = cv2.bitwise_or(handwriting, grown)
        reach = max(3, int(max(h, w) * self.near_ratio)) | 1
        near = cv2.dilate(seeds, np.ones((reach, reach), dtype=np.uint8)) > 0
        pencil = np.zeros_like(ink)
        if self.opencv.tone_detection:
            pencil = self.opencv._tone_mask(page_image)
            pencil[~near] = 0
        # Everything written in an answer zone, including answers Azure didn't read at all.
        answers = ((ink > 0) & (zones > 0)).astype(np.uint8) * 255

        circles = np.zeros_like(ink)
        found = 0
        if self.circle_detection:
            circles, found = self._option_circles(norm, ink * 255, printed_polys)

        # The OpenCV scribble (shape) pass is not used here: printed diagrams (polygons,
        # circles) have the same large, sparse, curved shape as a scribble.
        combined = handwriting | grown | pencil | circles | answers
        final = (combined > 0) & unprotected
        polygons = OpenCVHeuristicDetector._tiles(final, 3)
        log.info(
            "hybrid_detection",
            handwritten_words=len(handwritten_polys),
            azure_handwritten=len(words.handwritten),
            printed_words=len(printed_polys),
            option_circles=found,
            answer_zone_px=int(np.count_nonzero(zones)),
            grown_px=int(np.count_nonzero(grown)),
            pencil_px=int(np.count_nonzero(pencil)),
            polygons=len(polygons),
        )
        return polygons, protect


def build_detector(settings: Settings) -> HandwritingDetector:
    opencv = OpenCVHeuristicDetector(tone_detection=settings.opencv_pencil_detection)
    if settings.detector_backend is DetectorBackend.OPENCV:
        return opencv
    azure = AzureDocIntelDetector(
        endpoint=settings.azure_docintel_endpoint,
        key=settings.azure_docintel_key.get_secret_value(),
        model_id=settings.azure_docintel_model,
    )
    if settings.detector_backend is DetectorBackend.HYBRID:
        return HybridDetector(azure, opencv)
    return azure
