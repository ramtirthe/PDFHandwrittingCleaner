import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { getJob } from '../api/client';
import type { JobResponse, JobStatus } from '../types';
import { useJobPolling } from './useJobPolling';

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, getJob: vi.fn() };
});

const getJobMock = vi.mocked(getJob);

const JOB_ID = '0123456789abcdef0123456789abcdef';

function job(status: JobStatus, page: number): JobResponse {
  return {
    job_id: JOB_ID,
    status,
    progress: { page, total_pages: 3 },
    original_url: `/api/files/${JOB_ID}/original`,
    cleaned_url: status === 'done' ? `/api/files/${JOB_ID}/cleaned` : null,
    error: null,
    filename: 'scan.pdf',
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
  };
}

async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

describe('useJobPolling', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    getJobMock.mockReset();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('transitions queued → processing → done and stops polling on done', async () => {
    getJobMock
      .mockResolvedValueOnce(job('queued', 0))
      .mockResolvedValueOnce(job('processing', 1))
      .mockResolvedValueOnce(job('done', 3));

    const { result } = renderHook(() => useJobPolling(JOB_ID, 1500));

    await advance(0);
    expect(result.current.status).toBe('queued');
    expect(result.current.isPolling).toBe(true);
    expect(getJobMock).toHaveBeenCalledTimes(1);

    await advance(1500);
    expect(result.current.status).toBe('processing');
    expect(result.current.progress).toEqual({ page: 1, total_pages: 3 });

    await advance(1500);
    expect(result.current.status).toBe('done');
    expect(result.current.isPolling).toBe(false);
    expect(result.current.urls.cleaned).toContain(`/api/files/${JOB_ID}/cleaned`);
    expect(getJobMock).toHaveBeenCalledTimes(3);

    // No more requests after the terminal state.
    await advance(15_000);
    expect(getJobMock).toHaveBeenCalledTimes(3);
  });

  it('stops polling on unmount', async () => {
    getJobMock.mockResolvedValue(job('processing', 1));
    const { unmount } = renderHook(() => useJobPolling(JOB_ID, 1500));

    await advance(0);
    expect(getJobMock).toHaveBeenCalledTimes(1);
    unmount();
    await advance(10_000);
    expect(getJobMock).toHaveBeenCalledTimes(1);
  });

  it('does nothing without a job id', async () => {
    const { result } = renderHook(() => useJobPolling(null));
    await advance(5_000);
    expect(getJobMock).not.toHaveBeenCalled();
    expect(result.current.status).toBeNull();
    expect(result.current.isPolling).toBe(false);
  });
});
