"""Mask building and inpainting."""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import Sequence

import cv2
import httpx
import numpy as np
from numpy.typing import NDArray

from app.config import InpaintBackend, Settings
from app.services.detector import Image, Polygon

Mask = NDArray[np.uint8]


def build_mask(
    shape: tuple[int, ...],
    polygons: Sequence[Polygon],
    dilate_kernel: int = 3,
    dilate_iterations: int = 2,
) -> Mask:
    """Fill polygons white on black, then dilate to catch pen edges and anti-aliasing."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    contours = [
        np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
        for poly in polygons
        if len(poly) >= 3
    ]
    if contours:
        cv2.fillPoly(mask, contours, (255,))
    if dilate_iterations > 0 and mask.any():
        kernel = np.ones((dilate_kernel, dilate_kernel), dtype=np.uint8)
        mask = np.asarray(cv2.dilate(mask, kernel, iterations=dilate_iterations), dtype=np.uint8)
    return mask


def mask_coverage_pct(mask: Mask) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) * 100.0 / float(mask.size)


def composite(original: Image, inpainted: Image, mask: Mask) -> Image:
    """Copy inpainted pixels inside the mask only, so every pixel outside it is unchanged."""
    out = original.copy()
    selected = mask > 0
    out[selected] = inpainted[selected]
    return out


class Inpainter(ABC):
    name: str = "base"

    @abstractmethod
    def inpaint(self, image: Image, mask: Mask) -> Image: ...


class OpenCVInpainter(Inpainter):
    name = "opencv"

    def __init__(self, radius: int = 5) -> None:
        self.radius = radius

    def inpaint(self, image: Image, mask: Mask) -> Image:
        if not mask.any():
            return image.copy()
        result = np.asarray(
            cv2.inpaint(image, mask, float(self.radius), cv2.INPAINT_NS), dtype=np.uint8
        )
        return composite(image, result, mask)


class PaperInpainter(Inpainter):
    """Paint masked areas with the local paper colour (best for scanned documents).

    Diffusion inpainting (Navier-Stokes) pulls colour in from the mask edge, so any print
    touching the mask (dotted answer lines, letters) smears into grey blobs. On a document
    the right fill is simply the paper. It is estimated per channel with a morphological
    closing, which removes every stroke thinner than the kernel and keeps scan shading and
    paper tint. Pixels outside the mask are untouched.
    """

    name = "paper"

    def __init__(self, kernel_ratio: float = 0.015) -> None:
        self.kernel_ratio = kernel_ratio

    def inpaint(self, image: Image, mask: Mask) -> Image:
        if not mask.any():
            return image.copy()
        k = max(15, int(max(image.shape[:2]) * self.kernel_ratio)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        paper = np.asarray(cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel), dtype=np.uint8)
        # Smooth the estimate so the fill has no blocky edges.
        paper = np.asarray(cv2.GaussianBlur(paper, (0, 0), k / 4), dtype=np.uint8)
        return composite(image, paper, mask)


class LamaInpainter(Inpainter):
    """Calls an IOPaint (formerly Lama Cleaner) server running the ``lama`` model.

    Start one with ``iopaint start --model=lama --port=8080`` and set
    INPAINT_BACKEND=lama, LAMA_URL=http://host:8080. Uses ``POST /api/v1/inpaint`` with
    base64 image and mask fields.
    """

    name = "lama"

    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _b64_png(array: NDArray[np.uint8]) -> str:
        ok, buf = cv2.imencode(".png", array)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def inpaint(self, image: Image, mask: Mask) -> Image:
        if not mask.any():
            return image.copy()
        payload = {
            "image": self._b64_png(np.asarray(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))),
            "mask": self._b64_png(mask),
        }
        resp = httpx.post(f"{self.base_url}/api/v1/inpaint", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        decoded = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("Lama server returned an undecodable image")
        result = np.asarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        if result.shape != image.shape:
            result = np.asarray(
                cv2.resize(result, (image.shape[1], image.shape[0])), dtype=np.uint8
            )
        return composite(image, result, mask)


def build_inpainter(settings: Settings) -> Inpainter:
    if settings.inpaint_backend is InpaintBackend.LAMA:
        return LamaInpainter(settings.lama_url, settings.lama_timeout_seconds)
    if settings.inpaint_backend is InpaintBackend.PAPER:
        return PaperInpainter()
    return OpenCVInpainter(radius=settings.inpaint_radius)
