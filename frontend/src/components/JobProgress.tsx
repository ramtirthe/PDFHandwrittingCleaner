import { useEffect, useRef, useState } from 'react';
import { useJobPolling } from '../hooks/useJobPolling';
import type { JobResponse } from '../types';

/** Show the "is the worker running?" hint after a job sits in the queue this long. */
const STALLED_QUEUE_MS = 20_000;

interface JobProgressProps {
  jobId: string;
  /** Empty when resuming from the URL; the server's filename is used then. */
  filename: string;
  onComplete: (job: JobResponse) => void;
  onFailed: (message: string) => void;
  onCancel: () => void;
}

export default function JobProgress({
  jobId,
  filename,
  onComplete,
  onFailed,
  onCancel,
}: JobProgressProps) {
  // The hook stops polling and aborts in-flight requests when this component unmounts.
  const { job, status, progress, error } = useJobPolling(jobId);

  // Keep the latest callbacks without restarting effects, and notify the parent only once.
  const callbacks = useRef({ onComplete, onFailed });
  callbacks.current = { onComplete, onFailed };
  const notified = useRef(false);

  useEffect(() => {
    if (notified.current) return;
    if (status === 'done' && job) {
      notified.current = true;
      callbacks.current.onComplete(job);
    } else if (status === 'failed') {
      notified.current = true;
      callbacks.current.onFailed(job?.error ?? 'Processing failed');
    } else if (error) {
      notified.current = true;
      callbacks.current.onFailed(error);
    }
  }, [status, job, error]);

  // Nothing changes on the server while a job is queued with no worker running, so after a
  // while we say so instead of showing 0% forever.
  const [stalled, setStalled] = useState(false);
  useEffect(() => {
    if (status !== 'queued') {
      setStalled(false);
      return undefined;
    }
    const timer = setTimeout(() => setStalled(true), STALLED_QUEUE_MS);
    return () => clearTimeout(timer);
  }, [status]);

  const displayName = filename || job?.filename || 'Loading…';
  const total = progress?.total_pages ?? 0;
  const finished = progress?.page ?? 0;
  const percent = total > 0 ? Math.round((finished / total) * 100) : 0;
  const current = Math.min(finished + 1, total);

  let label = 'Connecting…';
  if (status === 'queued') label = 'Waiting in queue…';
  else if (status === 'processing' && total > 0) label = `Cleaning page ${current} of ${total}`;
  else if (status === 'processing') label = 'Preparing pages…';
  else if (status === 'done') label = 'Done';

  return (
    <div className="card mx-auto max-w-xl p-8">
      <p className="truncate text-sm text-slate-500 dark:text-slate-400" title={displayName}>
        {displayName}
      </p>
      <div className="mt-2 flex items-baseline justify-between">
        <h2 className="text-lg font-semibold" aria-live="polite">
          {label}
        </h2>
        <span className="text-sm tabular-nums text-slate-500 dark:text-slate-400">{percent}%</span>
      </div>
      <div
        className="mt-4 h-3 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label="Cleaning progress"
      >
        <div
          className={`h-full rounded-full bg-brand-500 transition-[width] duration-500 ${
            status === 'queued' ? 'animate-pulse' : ''
          }`}
          style={{ width: `${status === 'queued' ? 4 : percent}%` }}
        />
      </div>
      {stalled && (
        <p
          role="status"
          className="mt-4 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/10 dark:text-amber-300"
        >
          No worker has picked up this job yet. Make sure the Celery worker is running:{' '}
          <code className="font-mono text-xs">
            celery -A app.workers.celery_app:celery_app worker --pool=solo
          </code>
        </p>
      )}
      <div className="mt-6 flex justify-end">
        <button type="button" className="btn-secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  );
}
