# PDF Handwriting Cleaner

Upload a scanned PDF and get back a clean copy with the handwritten notes removed.
Handwriting is found with **Azure AI Document Intelligence**, or with an offline OpenCV
heuristic. It is then painted out with OpenCV inpainting.

## Architecture

```
 Browser (React 18 + Vite + Tailwind + react-pdf)
   │  Upload ──► Processing (polls every 1.5 s) ──► Compare / Download
   ▼
 ┌────────────────────┐  /api/*   ┌──────────────────────────────┐
 │ nginx (frontend)   │ ────────► │ FastAPI (backend, uvicorn)   │
 │ static SPA + proxy │           │  POST /api/jobs   upload+enqueue
 └────────────────────┘           │  GET  /api/jobs/{id} status  │
                                  │  GET  /api/files/{id}/{kind} │
                                  │  DELETE /api/jobs/{id}       │
                                  │  GET  /api/health            │
                                  └──────┬──────────────┬────────┘
                       job records (JSON)│              │ files
                         + Celery queue  ▼              ▼
                                  ┌────────────┐  ┌──────────────────────┐
                                  │   Redis    │  │ StorageService        │
                                  │ (AOF on)   │  │  LocalStorage ./storage│
                                  └─────┬──────┘  │  (S3 impl. later)     │
                                        │         └──────────▲───────────┘
                                        ▼                    │
                                  ┌──────────────────────────┴──────────┐
                                  │ Celery worker: process_pdf_task      │
                                  │  for each page:                      │
                                  │   render @300 DPI (PyMuPDF)          │
                                  │   → HandwritingDetector.detect()     │
                                  │       Azure DocIntel | OpenCV heur.  │
                                  │   → mask (fill + 3×3 dilate ×2)      │
                                  │   → Inpainter (cv2 NS r=5 | Lama)    │
                                  │   → append image page, same size     │
                                  │   → progress → Redis + update_state  │
                                  └──────────────────────────────────────┘
```

Design notes:

- **Job state lives in Redis** under `pdfcleaner:job:<job_id>`, so the API and worker can
  restart without losing it. Tasks use `acks_late` + `reject_on_worker_lost`, so a job that
  was running when a worker died is redelivered and starts again.
- **Pixels outside the mask are never changed.** Inpainted pixels are copied back inside the
  mask only, and pages are embedded losslessly (PNG/Flate).
- **The output has the same page count and page sizes as the input.** Each output page is
  created with the source page's `rect`. v1 output is flattened: images only, no text layer.
- Detectors (`HandwritingDetector`), inpainters (`Inpainter`) and storage (`StorageService`)
  are interfaces, chosen by environment variables.

## Project layout

```
backend/
  app/main.py                 FastAPI app factory, CORS, routes
  app/config.py               pydantic-settings, startup validation
  app/logging_config.py       structlog setup
  app/api/routes_jobs.py      endpoints
  app/api/deps.py             dependency singletons
  app/models/schemas.py       JobCreate, JobStatus, JobResult, JobRecord …
  app/services/storage.py     StorageService + LocalStorage
  app/services/job_store.py   Redis job records
  app/services/detector.py    HandwritingDetector, AzureDocIntelDetector, OpenCVHeuristicDetector
  app/services/cleaner.py     mask building, OpenCV / Lama inpainters
  app/services/pdf_processor.py  render → detect → clean → rebuild
  app/workers/celery_app.py   Celery app + process_pdf_task
  tests/                      pipeline + API tests
frontend/
  src/components/             PdfUploader, JobProgress, PdfCompareViewer, DownloadButton, ThemeToggle
  src/hooks/useJobPolling.ts  polling hook (+ vitest test)
  src/api/client.ts           axios client with error normalisation
  src/types/index.ts          shared types
docker-compose.yml            redis, backend, worker, frontend
```

## Quick start with Docker Compose

Requires Docker with Compose v2.24 or later.

```bash
cp backend/.env.example backend/.env
# Edit backend/.env and either:
#   - set AZURE_DOCINTEL_ENDPOINT and AZURE_DOCINTEL_KEY (see "Azure setup"), or
#   - set DETECTOR_BACKEND=opencv to try it without Azure.
docker compose up --build
```

- App: http://localhost:8080
- API docs: http://localhost:8001/docs
- Health: http://localhost:8001/api/health

Uploads and outputs are stored in the `storage` named volume and Redis data in `redis-data`.
`docker compose down -v` removes both.

## Local development (without Docker)

Requires Python 3.13 (pinned in `backend/.python-version`), Node 24 (pinned in
`frontend/.nvmrc`) and a Redis server (`brew install redis && redis-server`,
or `docker run -p 6379:6379 redis:7-alpine`).

```bash
# Backend
cd backend
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then fill in Azure, or set DETECTOR_BACKEND=opencv
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001

# Worker (second terminal, same venv, run from backend/)
celery -A app.workers.celery_app:celery_app worker --loglevel=INFO --concurrency=2
# On macOS, if the worker crashes during fork, add: --pool=solo

# Frontend (third terminal)
cd frontend
nvm use                         # or fnm use: picks Node 24 from .nvmrc
cp .env.example .env            # VITE_PROXY_TARGET=http://127.0.0.1:8001
npm install
npm run dev                     # http://localhost:5174 (proxies /api to :8001)
```

## Azure setup

1. In the Azure portal, select **Create a resource → "Document Intelligence"** (formerly Form
   Recognizer). Choose a region and the **S0** pricing tier. **F0** (free) works too, but limits
   each request to 4 MB and 20 calls/min. Large pages are sent as JPEG automatically to stay
   under 4 MB.
2. After deployment, open **Keys and Endpoint** and copy *Endpoint* and *KEY 1*.
3. Set these in `backend/.env` (never in `.env.example`, which is committed):
   ```
   DETECTOR_BACKEND=hybrid
   INPAINT_BACKEND=paper
   AZURE_DOCINTEL_ENDPOINT=https://<resource-name>.cognitiveservices.azure.com/
   AZURE_DOCINTEL_KEY=<key 1>
   AZURE_DOCINTEL_MODEL=prebuilt-read      # or prebuilt-layout
   ```
4. Check the connection: `curl localhost:8001/api/health` should show `"azure": {"ok": true}`.

If `DETECTOR_BACKEND=azure` but the endpoint or key is missing or malformed, the API and the
worker **refuse to start** and print a message naming the missing variable. If a page fails
in Azure, it is retried with exponential backoff (`DETECT_MAX_RETRIES`, default 3). After
that the job fails with an error such as `Page 4: handwriting detection failed after 4
attempts: …`.

How handwriting is mapped: the v4 API returns `styles[]` entries with `isHandwritten: true`
and character spans. This is the GA form of the older `appearance.style.name ==
"handwriting"`. Every word whose span overlaps a handwritten span is masked using its
polygon. The polygon is scaled from the API's page units to the 300 DPI render.

## Choosing a detector

| `DETECTOR_BACKEND` | What it removes | What it protects | Needs |
|---|---|---|---|
| `hybrid` (**default**) | Azure handwritten words, strokes running out of them (brackets, carries), pencil marks near them, and pencil circles around printed answer options | Azure's printed words; dark ruled, table and dotted answer lines (pixel-for-pixel) | Azure |
| `azure` | Azure handwritten word boxes only | nothing explicitly | Azure |
| `opencv` | large scribbles and light-grey pencil anywhere | dark print | nothing |

`INPAINT_BACKEND=paper` is the default and pairs with `hybrid`. It fills removed areas with the local paper
colour, so print touching the handwriting (dotted answer lines) isn't smeared.

The hybrid uses the worksheet layout, not just Azure's word types, which are often wrong
on photographed sheets (dark-pen answers read as print, labels read as handwriting, a label
merged with the answer next to it):

- **Answer lines.** Short standalone underlines (solid or dotted) are found on the page.
  Tables, boxes, diagram edges, underlined print and broken borders are ruled out. Anything
  written on an answer line is removed, and so is any "printed" number or amount there.
  Words and "(a)" labels stay.
- **Misread print.** A "handwritten" word that is as dark as print, print-sized and
  followed by more print on its line (a circled option "D. 27", a printed "⅓") is kept.
  Light pencil read as part of a printed sentence ("…0.45L of medicine. 450") is removed.
- **Margins.** Printed words are protected with a margin that scales with letter size,
  because Azure's word outlines are tight and letters spill past them on warped photos.

Known limits, even with `hybrid`:
- Where a pencil circle crosses a printed letter, that small piece of the circle is kept.
- Azure only recognises **text**. Student drawings, sketches and long strokes far from any
  handwritten word are kept.
- Hard-pressed pencil as dark as print, lying away from handwritten words, is kept.
- On pages with thin printed diagrams, the pencil pass can break printed outlines near
  circled answers. Set `OPENCV_PENCIL_DETECTION=false` for such documents.

## Using the OpenCV detector (no credentials)

```
DETECTOR_BACKEND=opencv
```

This detector flags connected ink components that are much taller than a typical printed
glyph and sparse (thin pen strokes over a large area). Ruled lines are ignored. It suits
scribbles, circles and marginal notes. It **cannot** reliably separate small neat
handwriting from print, and printed letters touching a scribble are erased with it. Use
Azure for real documents.

## Swapping the inpainter

`INPAINT_BACKEND=opencv` (the default) uses `cv2.inpaint(..., INPAINT_NS)` with
`INPAINT_RADIUS=5`. `INPAINT_BACKEND=lama` sends the image and mask to an
[IOPaint](https://github.com/Sanster/IOPaint) (the successor to Lama Cleaner) server at
`LAMA_URL`, e.g. `iopaint start --model=lama --port=8080`. Either way, only masked pixels change.

## Tests and quality checks

```bash
# Backend (from backend/, venv active)
pytest                          # synthetic end-to-end pipeline + API tests
mypy app/services               # strict mode
black --check app tests

# Frontend (from frontend/)
npm test                        # vitest: useJobPolling transitions and stop conditions
npm run typecheck               # tsc strict, zero errors
npm run build
```

`tests/test_pdf_processor.py` builds a 2-page PDF with PIL. Page 1 has printed text lines
with blue Bézier scribbles over them; page 2 has printed text only. The test runs the whole
pipeline with `OpenCVHeuristicDetector` and checks that:
- the output exists, and its page count and page sizes match the input exactly
- pixels inside the mask changed, and more than 95% of the blue ink is gone
- every pixel outside the mask is identical, including a sampled top-left text region
- the page with no handwriting is unchanged

It also checks that retries stop and the error names the page, and it tests the Azure
span-to-polygon mapping with a canned response.

## Environment variables

Every variable is documented in [backend/.env.example](backend/.env.example) and
[frontend/.env.example](frontend/.env.example).

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/jobs` | multipart `file` (PDF ≤ 50 MB) → `202 {job_id, status_url}`; 415 if not a PDF, 413 if too large, 422 if unreadable |
| GET | `/api/jobs/{id}` | `{status, progress: {page, total_pages}, original_url, cleaned_url, error, …}` |
| GET | `/api/files/{id}/original\|cleaned` | streams the PDF; add `?download=true` for `Content-Disposition: attachment` |
| DELETE | `/api/jobs/{id}` | revokes the task, deletes files and the record |
| GET | `/api/health` | Redis + Azure connectivity (503 if degraded) |
| GET | `/api/health/live` | process liveness (used by the container healthcheck) |
