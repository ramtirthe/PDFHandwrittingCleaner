import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import toast, { Toaster } from 'react-hot-toast';
import { deleteJob, resolveApiUrl } from './api/client';
import DownloadButton from './components/DownloadButton';
import JobProgress from './components/JobProgress';
import PdfUploader from './components/PdfUploader';
import ThemeToggle from './components/ThemeToggle';
import type { JobResponse } from './types';

// pdf.js is large, so it is only loaded when the comparison view is shown.
const PdfCompareViewer = lazy(() => import('./components/PdfCompareViewer'));

type Stage =
  | { kind: 'upload' }
  | { kind: 'processing'; jobId: string; filename: string }
  | { kind: 'compare'; job: JobResponse };

const JOB_PARAM = 'job';
const JOB_ID_PATTERN = /^[0-9a-f]{32}$/;

/** Resume the job named in the URL (?job=<id>) so a page reload doesn't lose it. */
function initialStage(): Stage {
  const jobId = new URLSearchParams(window.location.search).get(JOB_PARAM);
  return jobId && JOB_ID_PATTERN.test(jobId)
    ? { kind: 'processing', jobId, filename: '' }
    : { kind: 'upload' };
}

function stageJobId(stage: Stage): string | null {
  if (stage.kind === 'processing') return stage.jobId;
  if (stage.kind === 'compare') return stage.job.job_id;
  return null;
}

export default function App() {
  const [stage, setStage] = useState<Stage>(initialStage);

  // Keep ?job=<id> in the address bar in step with the current job.
  useEffect(() => {
    const url = new URL(window.location.href);
    const jobId = stageJobId(stage);
    if (jobId) url.searchParams.set(JOB_PARAM, jobId);
    else url.searchParams.delete(JOB_PARAM);
    if (url.href !== window.location.href) window.history.replaceState(null, '', url);
  }, [stage]);

  const handleUploaded = useCallback((jobId: string, filename: string) => {
    setStage({ kind: 'processing', jobId, filename });
  }, []);

  const handleComplete = useCallback((job: JobResponse) => {
    toast.success('Handwriting removed');
    setStage({ kind: 'compare', job });
  }, []);

  const handleFailed = useCallback((message: string) => {
    toast.error(`Job failed: ${message}`, { duration: 8000 });
    setStage({ kind: 'upload' });
  }, []);

  const handleCancel = useCallback((jobId: string) => {
    setStage({ kind: 'upload' });
    deleteJob(jobId).catch(() => {
      /* best effort: the job may already be gone */
    });
  }, []);

  return (
    <div className="min-h-screen">
      <Toaster
        position="top-right"
        toastOptions={{
          className: 'dark:!bg-slate-800 dark:!text-slate-100',
        }}
      />
      <header className="border-b border-slate-200 bg-white/80 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4">
          <div>
            <h1 className="text-xl font-bold">PDF Handwriting Cleaner</h1>
            <p className="text-sm text-slate-500 dark:text-slate-400">
              Remove handwritten notes from scanned documents
            </p>
          </div>
          <ThemeToggle />
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-10">
        <ol className="mb-8 flex justify-center gap-6 text-sm" aria-label="Progress">
          {(['upload', 'processing', 'compare'] as const).map((step, i) => (
            <li
              key={step}
              className={
                stage.kind === step
                  ? 'font-semibold text-brand-600 dark:text-brand-500'
                  : 'text-slate-400 dark:text-slate-500'
              }
            >
              {i + 1}. {step === 'upload' ? 'Upload' : step === 'processing' ? 'Processing' : 'Compare & download'}
            </li>
          ))}
        </ol>

        {stage.kind === 'upload' && (
          <div className="mx-auto max-w-2xl">
            <PdfUploader onUploaded={handleUploaded} />
          </div>
        )}

        {stage.kind === 'processing' && (
          <JobProgress
            key={stage.jobId}
            jobId={stage.jobId}
            filename={stage.filename}
            onComplete={handleComplete}
            onFailed={handleFailed}
            onCancel={() => handleCancel(stage.jobId)}
          />
        )}

        {stage.kind === 'compare' && stage.job.cleaned_url && (
          <div className="card space-y-6 p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0">
                <h2 className="truncate text-lg font-semibold" title={stage.job.filename}>
                  {stage.job.filename}
                </h2>
                <p className="text-sm text-slate-500 dark:text-slate-400">
                  {stage.job.progress.total_pages} page{stage.job.progress.total_pages === 1 ? '' : 's'}{' '}
                  cleaned
                </p>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setStage({ kind: 'upload' })}
                >
                  Clean another
                </button>
                <DownloadButton jobId={stage.job.job_id} />
              </div>
            </div>
            <Suspense
              fallback={<p className="py-20 text-center text-sm text-slate-500">Loading viewer…</p>}
            >
              <PdfCompareViewer
                originalUrl={resolveApiUrl(stage.job.original_url)}
                cleanedUrl={resolveApiUrl(stage.job.cleaned_url)}
              />
            </Suspense>
          </div>
        )}
      </main>
    </div>
  );
}
