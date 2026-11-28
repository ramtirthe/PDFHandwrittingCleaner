"""End-to-end tests of the PDF pipeline on a synthetic scanned document.

Page 1: printed text lines with blue bezier scribbles drawn over the middle of the page.
Page 2: printed text only.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import pymupdf
import numpy as np
import pytest
from azure.ai.documentintelligence.models import AnalyzeResult
from PIL import Image, ImageDraw, ImageFont

from app.services.cleaner import OpenCVInpainter, PaperInpainter, build_mask
from app.services.detector import (
    AzureDocIntelDetector,
    DetectionError,
    HandwritingDetector,
    HybridDetector,
    OpenCVHeuristicDetector,
    PageWords,
    Polygon,
)
from app.services.pdf_processor import PageProcessingError, PdfProcessor, render_page
from app.services.storage import LocalStorage, output_key, page_key, upload_key

DPI = 300
PAGE_W_PT, PAGE_H_PT = 612, 792  # US Letter
PAGE_W_PX, PAGE_H_PX = PAGE_W_PT * DPI // 72, PAGE_H_PT * DPI // 72  # 2550 x 3300
INK_BLUE = (25, 45, 200)
CORNER = (slice(0, 450), slice(0, 900))  # top-left region: printed text, no scribbles


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _bezier(p0, p1, p2, p3, steps: int = 200) -> list[tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _printed_page() -> Image.Image:
    img = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(img)
    font = _font(42)
    for row, y in enumerate(range(160, PAGE_H_PX - 200, 90)):
        draw.text(
            (160, y),
            f"Line {row:02d}: The quick brown fox jumps over the lazy dog.",
            fill="black",
            font=font,
        )
    return img


def _scribbled_page(seed: int = 7) -> Image.Image:
    img = _printed_page()
    draw = ImageDraw.Draw(img)
    rng = random.Random(seed)
    for _ in range(6):
        pts = [(rng.uniform(500, 2000), rng.uniform(1300, 2500)) for _ in range(4)]
        draw.line(_bezier(*pts), fill=INK_BLUE, width=7, joint="curve")
    return img


def _make_pdf(path: Path) -> None:
    doc = pymupdf.open()
    for image in (_scribbled_page(), _printed_page()):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        page = doc.new_page(width=PAGE_W_PT, height=PAGE_H_PT)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)
    doc.close()


def _blue_pixels(image: np.ndarray) -> int:
    r, g, b = (image[:, :, i].astype(int) for i in range(3))
    return int(np.count_nonzero((b > 150) & (r < 110) & (g < 130)))


def _embedded_image(doc: pymupdf.Document, index: int) -> np.ndarray:
    xref = doc[index].get_images(full=True)[0][0]
    data = doc.extract_image(xref)["image"]
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@pytest.fixture()
def storage(tmp_path: Path) -> LocalStorage:
    return LocalStorage(tmp_path / "storage")


@pytest.fixture()
def uploaded_job(storage: LocalStorage, tmp_path: Path) -> str:
    job_id = "a" * 32
    pdf_path = tmp_path / "synthetic.pdf"
    _make_pdf(pdf_path)
    storage.put_bytes(upload_key(job_id), pdf_path.read_bytes())
    return job_id


def test_end_to_end_with_opencv_detector(storage: LocalStorage, uploaded_job: str) -> None:
    detector = OpenCVHeuristicDetector()
    inpainter = OpenCVInpainter(radius=5)
    processor = PdfProcessor(detector, inpainter, storage, dpi=DPI, dilate_iterations=2)
    progress: list[tuple[int, int]] = []

    result = processor.process(
        uploaded_job,
        upload_key(uploaded_job),
        output_key(uploaded_job),
        on_progress=lambda page, total: progress.append((page, total)),
    )

    # Output exists; page count and dimensions match exactly; progress was reported per page.
    assert storage.exists(output_key(uploaded_job))
    assert storage.exists(page_key(uploaded_job, 1)) and storage.exists(page_key(uploaded_job, 2))
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert result.total_pages == 2

    src = pymupdf.open(stream=storage.get_bytes(upload_key(uploaded_job)), filetype="pdf")
    out = pymupdf.open(stream=storage.get_bytes(output_key(uploaded_job)), filetype="pdf")
    assert out.page_count == src.page_count
    for i in range(src.page_count):
        assert out[i].rect == src[i].rect

    # Page 1: rebuild the exact mask the pipeline used and compare pixels.
    original = render_page(src[0], DPI)
    cleaned = _embedded_image(out, 0)
    assert cleaned.shape == original.shape
    mask = build_mask(original.shape, detector.detect(original), dilate_iterations=2) > 0

    assert mask.any(), "detector found no scribbles"
    assert result.pages[0].masked_area_pct > 0
    # Masked regions differ from the input.
    changed_in_mask = np.any(cleaned[mask] != original[mask], axis=-1).mean()
    assert changed_in_mask > 0.2
    # Scribbles are actually gone: almost no blue ink remains.
    assert _blue_pixels(original) > 10_000
    assert _blue_pixels(cleaned) < 0.05 * _blue_pixels(original)
    # Every pixel outside the mask is identical, including the printed-text corner sample.
    assert np.array_equal(cleaned[~mask], original[~mask])
    corner_before, corner_after = original[CORNER], cleaned[CORNER]
    assert (corner_before < 128).any(), "corner sample should contain printed text"
    assert np.array_equal(corner_before, corner_after)

    # Page 2 has no handwriting, so the heuristic leaves it untouched.
    assert result.pages[1].polygons == 0
    assert np.array_equal(_embedded_image(out, 1), render_page(src[1], DPI))
    src.close()
    out.close()


class _AlwaysFailingDetector(HandwritingDetector):
    name = "failing"

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, page_image: np.ndarray) -> list[Polygon]:
        self.calls += 1
        raise DetectionError("service unavailable")


def test_detection_retries_then_fails_with_page_number(
    storage: LocalStorage, uploaded_job: str
) -> None:
    detector = _AlwaysFailingDetector()
    processor = PdfProcessor(
        detector, OpenCVInpainter(), storage, dpi=72, max_retries=3, retry_backoff_seconds=0
    )
    with pytest.raises(PageProcessingError) as excinfo:
        processor.process(uploaded_job, upload_key(uploaded_job), output_key(uploaded_job))
    assert excinfo.value.page_number == 1
    assert "Page 1" in str(excinfo.value)
    assert detector.calls == 4  # first attempt + 3 retries
    assert not storage.exists(output_key(uploaded_job))


def test_azure_result_mapping_scales_handwritten_words_only() -> None:
    result = AnalyzeResult(
        {
            "apiVersion": "2024-11-30",
            "modelId": "prebuilt-read",
            "content": "Printed scribble",
            "styles": [
                {"isHandwritten": True, "spans": [{"offset": 8, "length": 8}], "confidence": 0.9}
            ],
            "pages": [
                {
                    "pageNumber": 1,
                    "width": 8.5,
                    "height": 11.0,
                    "unit": "inch",
                    "spans": [{"offset": 0, "length": 16}],
                    "words": [
                        {
                            "content": "Printed",
                            "polygon": [1, 1, 2, 1, 2, 1.2, 1, 1.2],
                            "span": {"offset": 0, "length": 7},
                            "confidence": 0.99,
                        },
                        {
                            "content": "scribble",
                            "polygon": [3, 4, 4, 4, 4, 4.5, 3, 4.5],
                            "span": {"offset": 8, "length": 8},
                            "confidence": 0.8,
                        },
                    ],
                }
            ],
        }
    )
    polygons = AzureDocIntelDetector.polygons_from_result(result, PAGE_W_PX, PAGE_H_PX)
    assert polygons == [[(900.0, 1200.0), (1200.0, 1200.0), (1200.0, 1350.0), (900.0, 1350.0)]]


def test_opencv_detector_removes_pencil_but_keeps_print() -> None:
    """Grey pencil answers next to black print: pencil is masked, print is untouched."""
    img = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(img)
    pencil = (150, 150, 155)
    for row, y in enumerate(range(200, 2000, 180)):
        draw.text((200, y), f"Q{row}. Work out 12 x 34 =", fill="black", font=_font(42))
        draw.text((1300, y - 10), f"{408 + row}", fill=pencil, font=_font(70))
    page = np.asarray(img)
    print_region = (slice(150, 2000), slice(150, 1200))
    pencil_pixels = np.all(page == pencil, axis=-1)

    detector = OpenCVHeuristicDetector()
    mask = build_mask(page.shape, detector.detect(page), dilate_iterations=2) > 0
    cleaned = OpenCVInpainter().inpaint(page, mask.astype(np.uint8) * 255)

    assert (mask[pencil_pixels]).mean() > 0.95, "pencil strokes should be masked"
    assert not mask[print_region].any(), "printed questions must not be masked"
    assert np.array_equal(cleaned[print_region], page[print_region])
    # Count pencil-grey pixels left in the answer column only. The black print's
    # anti-aliased edges are the same grey and must stay.
    answers = (slice(0, PAGE_H_PX), slice(1250, PAGE_W_PX))
    remaining = np.all(np.abs(cleaned[answers].astype(int) - pencil) < 25, axis=-1).sum()
    assert remaining < 0.05 * pencil_pixels.sum()


class _FakeAzure(AzureDocIntelDetector):
    """Stands in for Azure: returns fixed word boxes, no network."""

    def __init__(self, words: PageWords) -> None:
        self._words = words

    def analyze(self, page_image: np.ndarray) -> PageWords:
        return self._words


def _box(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_hybrid_removes_handwriting_and_protects_print_and_dotted_lines() -> None:
    img = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(img)
    draw.text((200, 300), "What is 4/9 of 117?", fill="black", font=_font(48))
    draw.text((200, 600), "Answer", fill="black", font=_font(40))
    for x in range(360, 900, 10):  # printed dotted answer line
        draw.rectangle([x, 640, x + 3, 643], fill="black")
    pencil = (140, 140, 150)
    draw.text((420, 560), "52", fill=pencil, font=_font(90))  # answer written over the dots
    draw.line([(1212, 400), (1212, 500)], fill=pencil, width=6)  # bracket running out of "13"
    draw.text((1215, 380), "13", fill=pencil, font=_font(70))
    page = np.asarray(img)

    words = PageWords(
        handwritten=[_box(410, 560, 560, 660), _box(1210, 380, 1320, 460)],
        printed=[_box(195, 295, 760, 360), _box(195, 595, 345, 650)],
    )
    detector = HybridDetector(_FakeAzure(words))
    polygons, protected = detector.detect_with_protection(page)
    assert protected is not None
    mask = build_mask(page.shape, polygons, dilate_iterations=2)
    mask[protected > 0] = 0
    cleaned = PaperInpainter().inpaint(page, mask)

    pencil_px = np.all(page == pencil, axis=-1)
    assert (mask[pencil_px] > 0).mean() > 0.97, "answer, bracket and '13' should all be removed"
    assert np.all(np.abs(cleaned[pencil_px].astype(int) - 255) < 30), "filled with paper"
    # Printed question, 'Answer' and every printed dot are pixel-identical.
    black = np.all(page < 60, axis=-1)
    assert np.array_equal(cleaned[black], page[black])


def test_paper_inpainter_fills_with_paper_and_keeps_outside() -> None:
    page = np.full((600, 600, 3), 235, dtype=np.uint8)  # off-white paper
    page[:, :300] = 215  # scan shading on the left half
    page[290:300, 100:500] = (40, 40, 40)  # a stroke
    mask = np.zeros((600, 600), dtype=np.uint8)
    mask[285:305, 95:505] = 255
    out = PaperInpainter().inpaint(page, mask)
    assert abs(int(out[295, 150, 0]) - 215) <= 6  # left: shaded paper
    assert abs(int(out[295, 450, 0]) - 235) <= 6  # right: brighter paper
    assert np.array_equal(out[mask == 0], page[mask == 0])


def test_hybrid_removes_pencil_circles_around_printed_options() -> None:
    img = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(img)
    font = _font(40)
    labels = {"A. 10": 300, "B. 15": 600, "C. 12": 900, "D. 45": 1200}
    boxes = {}
    for text, x in labels.items():
        draw.text((x, 1000), text, fill="black", font=font)
        x0, y0, x1, y1 = draw.textbbox((x, 1000), text, font=font)
        boxes[text] = _box(x0 - 2, y0 - 2, x1 + 2, y1 + 2)
    pencil = (150, 150, 158)
    # Two neighbouring circled answers, drawn as wobbly hand-drawn loops.
    rng = np.random.default_rng(3)
    for text in ("B. 15", "C. 12"):
        x0, y0 = boxes[text][0]
        x1, y1 = boxes[text][2]
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + 22, (y1 - y0) / 2 + 20
        t = np.linspace(0, 2 * np.pi, 60)
        wobble = 1 + 0.06 * np.sin(5 * t + rng.uniform(0, 6)) + rng.normal(0, 0.015, t.size)
        loop = [(cx + rx * k * np.cos(a), cy + ry * k * np.sin(a)) for a, k in zip(t, wobble)]
        draw.line(loop, fill=pencil, width=5, joint="curve")
    page = np.asarray(img)

    detector = HybridDetector(_FakeAzure(PageWords(printed=list(boxes.values()))))
    polygons, protected = detector.detect_with_protection(page)
    assert protected is not None
    mask = build_mask(page.shape, polygons, dilate_iterations=2)
    mask[protected > 0] = 0
    cleaned = PaperInpainter().inpaint(page, mask)

    pencil_px = np.all(page == pencil, axis=-1)
    assert (mask[pencil_px] > 0).mean() > 0.9, "both circles should be removed"
    black = np.all(page < 60, axis=-1)
    assert np.array_equal(cleaned[black], page[black]), "printed options untouched"


def test_hybrid_corrects_azure_misreads() -> None:
    img = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(img)
    font = _font(40)
    draw.text((300, 500), "The bottle holds 0.45L.", fill="black", font=font)
    sentence = _box(*draw.textbbox((300, 500), "The bottle holds 0.45L.", font=font))
    draw.text((760, 495), "450", fill=(150, 150, 158), font=_font(50))  # pencil next to it
    pencil_word = _box(*draw.textbbox((760, 495), "450", font=_font(50)))
    draw.text((300, 800), "A. 20   B. 30", fill="black", font=font)
    line = _box(*draw.textbbox((300, 800), "A. 20   B. 30", font=font))
    draw.text((580, 800), "D. 27", fill="black", font=font)  # printed, but circled
    circled = _box(*draw.textbbox((580, 800), "D. 27", font=font))
    draw.text((760, 800), "E. 21", fill="black", font=font)  # the next option follows it
    next_option = _box(*draw.textbbox((760, 800), "E. 21", font=font))
    page = np.asarray(img)

    detector = HybridDetector(
        _FakeAzure(
            PageWords(handwritten=[circled], printed=[sentence, pencil_word, line, next_option])
        )
    )
    norm = detector._normalized_gray(page)
    no_zones = np.zeros(norm.shape, dtype=np.uint8)
    handwritten, printed = detector._split_words(detector.azure.analyze(page), norm, no_zones, 30.0)
    assert pencil_word in handwritten, "light pencil read as print is handwriting"
    assert circled in printed, "dark, print-height word followed by print is print"


def test_hybrid_answer_lines_remove_answers_but_keep_print_and_tables() -> None:
    """Dark-pen answers on answer lines go, even when Azure calls them print; labels,
    question text above a line and a printed table of numbers stay."""
    img = Image.new("RGB", (PAGE_W_PX, PAGE_H_PX), "white")
    draw = ImageDraw.Draw(img)
    font = _font(60)
    pen = (25, 25, 30)  # dark pen: same tone as print
    printed: list[Polygon] = []
    texts: list[str] = []

    def put(xy: tuple[int, int], text: str, fill: tuple[int, int, int] | str = "black") -> Polygon:
        draw.text(xy, text, fill=fill, font=font)
        return _box(*draw.textbbox(xy, text, font=font))

    for row, (label, answer) in enumerate([("1  60", "6"), ("2  250", "25"), ("3  46", "4.6")]):
        y = 400 + row * 200
        printed.append(put((200, y), label))
        texts.append(label)
        draw.line([(480, y + 75), (900, y + 75)], fill="black", width=4)  # answer line
        printed.append(put((520, y), answer, fill=pen))  # Azure misreads it as print
        texts.append(answer)
    # Question text that sits above an answer line must stay.
    printed.append(put((1200, 400), "roll is this?"))
    texts.append("roll is this?")
    draw.line([(1250, 475), (1700, 475)], fill="black", width=4)
    # A small printed table: stacked rows of numbers.
    for r in range(3):
        draw.line([(300, 1300 + r * 70), (1100, 1300 + r * 70)], fill="black", width=3)
    for c, n in enumerate(["15", "40", "70"]):
        printed.append(put((350 + c * 250, 1310), n))
        texts.append(n)
    page = np.asarray(img)

    words = PageWords(printed=printed, printed_text=texts)
    detector = HybridDetector(_FakeAzure(words))
    polygons, protected = detector.detect_with_protection(page)
    assert protected is not None
    mask = build_mask(page.shape, polygons, dilate_iterations=2)
    mask[protected > 0] = 0
    cleaned = PaperInpainter().inpaint(page, mask)

    answer_px = np.all(page == pen, axis=-1)
    assert (mask[answer_px] > 0).mean() > 0.95, "answers on the lines are removed"
    black = np.all(page == 0, axis=-1)
    assert np.array_equal(cleaned[black], page[black]), "labels, question text, table kept"
