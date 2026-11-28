import { useEffect, useState } from 'react';
import { getJob, isCancel, normalizeError, resolveApiUrl } from '../api/client';
import type { JobProgress, JobResponse, JobStatus, JobUrls } from '../types';

export const DEFAULT_POLL_INTERVAL_MS = 1500;
/** Stop after this many transient errors in a row (network blips are retried). */
const MAX_CONSECUTIVE_FAILURES = 5;

export interface UseJobPollingResult {
  job: JobResponse | null;
  status: JobStatus | null;
  progress: JobProgress | null;
  urls: JobUrls;
  /** Set when polling itself fails (job not found, server unreachable). */
  error: string | null;
  isPolling: boolean;
}

const TERMINAL: ReadonlySet<JobStatus> = new Set<JobStatus>(['done', 'failed']);

/**
 * Polls GET /api/jobs/{jobId} until the job is done or failed.
 * Each request waits for the previous one to finish (no overlap). Unmounting, or changing
 * jobId, cancels the timer and any request in flight.
 */
export function useJobPolling(
  jobId: string | null,
  intervalMs: number = DEFAULT_POLL_INTERVAL_MS,
): UseJobPollingResult {
  const [job, setJob] = useState<JobResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isPolling, setIsPolling] = useState(false);

  useEffect(() => {
    setJob(null);
    setError(null);
    if (!jobId) {
      setIsPolling(false);
      return undefined;
    }

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let failures = 0;
    const controller = new AbortController();
    setIsPolling(true);

    const poll = async (): Promise<void> => {
      try {
        const next = await getJob(jobId, controller.signal);
        if (cancelled) return;
        failures = 0;
        setJob(next);
        if (TERMINAL.has(next.status)) {
          setIsPolling(false);
          return;
        }
      } catch (err) {
        if (cancelled || isCancel(err)) return;
        const normalized = normalizeError(err);
        failures += 1;
        if (normalized.status === 404 || failures >= MAX_CONSECUTIVE_FAILURES) {
          setError(normalized.message);
          setIsPolling(false);
          return;
        }
      }
      timer = setTimeout(() => void poll(), intervalMs);
    };

    void poll();

    return () => {
      cancelled = true;
      controller.abort();
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [jobId, intervalMs]);

  return {
    job,
    status: job?.status ?? null,
    progress: job?.progress ?? null,
    urls: {
      original: job ? resolveApiUrl(job.original_url) : null,
      cleaned: job?.cleaned_url ? resolveApiUrl(job.cleaned_url) : null,
    },
    error,
    isPolling,
  };
}
