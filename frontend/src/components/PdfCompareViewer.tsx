import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type RefObject,
  type UIEvent,
} from 'react';
import { Document, Page, pdfjs } from 'react-pdf';

pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url,
).toString();

type Zoom = 'fit' | 'zoom';
const ZOOM_FACTOR = 2;
const PANE_GAP_PX = 16;

interface PdfCompareViewerProps {
  originalUrl: string;
  cleanedUrl: string;
}

function useElementWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.floor(entry.contentRect.width));
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}

interface PaneProps {
  title: string;
  url: string;
  page: number;
  width: number;
  onLoaded: (numPages: number) => void;
  paneRef: RefObject<HTMLDivElement>;
  onScroll: (e: UIEvent<HTMLDivElement>) => void;
  scrollable: boolean;
}

function Pane({ title, url, page, width, onLoaded, paneRef, onScroll, scrollable }: PaneProps) {
  const placeholder = (text: string) => (
    <div className="flex h-96 items-center justify-center text-sm text-slate-500">{text}</div>
  );
  return (
    <section className="min-w-0 flex-1">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
        {title}
      </h3>
      <div
        ref={paneRef}
        onScroll={onScroll}
        className={`rounded-lg border border-slate-200 bg-slate-100 dark:border-slate-800 dark:bg-slate-950 ${
          scrollable ? 'max-h-[75vh] overflow-auto' : 'overflow-hidden'
        }`}
      >
        {width > 0 && (
          <Document
            file={url}
            onLoadSuccess={({ numPages }) => onLoaded(numPages)}
            loading={placeholder('Loading PDF…')}
            error={placeholder('Could not load PDF')}
          >
            <Page
              pageNumber={page}
              width={width}
              renderTextLayer={false}
              renderAnnotationLayer={false}
              loading={placeholder('Rendering page…')}
              className="mx-auto shadow"
            />
          </Document>
        )}
      </div>
    </section>
  );
}

export default function PdfCompareViewer({ originalUrl, cleanedUrl }: PdfCompareViewerProps) {
  const { ref: containerRef, width: containerWidth } = useElementWidth<HTMLDivElement>();
  const [numPages, setNumPages] = useState(0);
  const [page, setPage] = useState(1);
  const [pageInput, setPageInput] = useState('1');
  const [zoom, setZoom] = useState<Zoom>('fit');

  const leftRef = useRef<HTMLDivElement>(null);
  const rightRef = useRef<HTMLDivElement>(null);
  const syncing = useRef(false);

  const paneWidth = Math.max(0, Math.floor((containerWidth - PANE_GAP_PX) / 2));
  const pageWidth = zoom === 'fit' ? paneWidth : paneWidth * ZOOM_FACTOR;

  const goTo = useCallback(
    (target: number) => {
      if (numPages === 0) return;
      const clamped = Math.min(Math.max(1, Math.round(target)), numPages);
      setPage(clamped);
      setPageInput(String(clamped));
    },
    [numPages],
  );

  // Keep the two panes scrolled to the same spot when zoomed in.
  const syncScroll = (source: HTMLDivElement | null, target: HTMLDivElement | null) => {
    if (!source || !target || syncing.current) return;
    syncing.current = true;
    target.scrollTop = source.scrollTop;
    target.scrollLeft = source.scrollLeft;
    requestAnimationFrame(() => {
      syncing.current = false;
    });
  };

  // Reset scroll position when the page or zoom changes.
  useEffect(() => {
    for (const el of [leftRef.current, rightRef.current]) {
      if (el) {
        el.scrollTop = 0;
        el.scrollLeft = 0;
      }
    }
  }, [page, zoom]);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.key === 'ArrowLeft') goTo(page - 1);
    if (e.key === 'ArrowRight') goTo(page + 1);
  };

  return (
    <div className="space-y-4" onKeyDown={onKeyDown} tabIndex={-1}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => goTo(page - 1)}
            disabled={page <= 1}
            aria-label="Previous page"
          >
            ‹ Prev
          </button>
          <label className="flex items-center gap-2 text-sm">
            Page
            <input
              type="number"
              min={1}
              max={numPages || 1}
              value={pageInput}
              onChange={(e) => setPageInput(e.target.value)}
              onBlur={() => goTo(Number(pageInput) || page)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') goTo(Number(pageInput) || page);
              }}
              className="w-16 rounded-md border border-slate-300 bg-white px-2 py-1 text-center tabular-nums dark:border-slate-700 dark:bg-slate-900"
              aria-label="Page number"
            />
            of {numPages || '–'}
          </label>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => goTo(page + 1)}
            disabled={numPages === 0 || page >= numPages}
            aria-label="Next page"
          >
            Next ›
          </button>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={() => setZoom((z) => (z === 'fit' ? 'zoom' : 'fit'))}
          aria-pressed={zoom === 'zoom'}
        >
          {zoom === 'fit' ? `Zoom ${ZOOM_FACTOR}×` : 'Fit width'}
        </button>
      </div>

      <div ref={containerRef} className="flex flex-col gap-4 md:flex-row" style={{ gap: PANE_GAP_PX }}>
        <Pane
          title="Original"
          url={originalUrl}
          page={page}
          width={pageWidth}
          onLoaded={setNumPages}
          paneRef={leftRef}
          onScroll={() => syncScroll(leftRef.current, rightRef.current)}
          scrollable={zoom === 'zoom'}
        />
        <Pane
          title="Cleaned"
          url={cleanedUrl}
          page={page}
          width={pageWidth}
          onLoaded={() => undefined}
          paneRef={rightRef}
          onScroll={() => syncScroll(rightRef.current, leftRef.current)}
          scrollable={zoom === 'zoom'}
        />
      </div>
    </div>
  );
}
