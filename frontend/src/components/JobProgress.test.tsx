import { act, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { getJob } from '../api/client';
import type { JobResponse, JobStatus } from '../types';
import JobProgress from './JobProgress';

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>();
  return { ...actual, getJob: vi.fn() };
});

const getJobMock = vi.mocked(getJob);
const JOB_ID = 'abcdefabcdefabcdefabcdefabcdefab';

function job(status: JobStatus, page: number): JobResponse {
  return {
    job_id: JOB_ID,
    status,
    progress: { page, total_pages: 2 },
    original_url: `/api/files/${JOB_ID}/original`,
    cleaned_url: status === 'done' ? `/api/files/${JOB_ID}/cleaned` : null,
    error: status === 'failed' ? 'Page 2: boom' : null,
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

describe('JobProgress', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    getJobMock.mockReset();
  });
  afterEach(() => vi.useRealTimers());

  it('shows page progress, then hands the finished job to onComplete exactly once', async () => {
    getJobMock
      .mockResolvedValueOnce(job('processing', 1))
      .mockResolvedValue(job('done', 2));
    const onComplete = vi.fn();
    const onFailed = vi.fn();

    render(
      <JobProgress
        jobId={JOB_ID}
        filename=""
        onComplete={onComplete}
        onFailed={onFailed}
        onCancel={() => undefined}
      />,
    );

    await advance(0);
    expect(screen.getByText('Cleaning page 2 of 2')).toBeTruthy();
    expect(screen.getByText('scan.pdf')).toBeTruthy(); // name from the server when resuming

    await advance(1500);
    expect(onComplete).toHaveBeenCalledTimes(1);
    expect(onComplete.mock.calls[0]?.[0]).toMatchObject({ status: 'done', job_id: JOB_ID });
    expect(onFailed).not.toHaveBeenCalled();
  });

  it('reports a failed job with the server error', async () => {
    getJobMock.mockResolvedValue(job('failed', 1));
    const onFailed = vi.fn();
    render(
      <JobProgress
        jobId={JOB_ID}
        filename="scan.pdf"
        onComplete={() => undefined}
        onFailed={onFailed}
        onCancel={() => undefined}
      />,
    );
    await advance(0);
    expect(onFailed).toHaveBeenCalledWith('Page 2: boom');
  });

  it('warns when the job sits in the queue (no worker running)', async () => {
    getJobMock.mockResolvedValue(job('queued', 0));
    render(
      <JobProgress
        jobId={JOB_ID}
        filename="scan.pdf"
        onComplete={() => undefined}
        onFailed={() => undefined}
        onCancel={() => undefined}
      />,
    );
    await advance(0);
    expect(screen.queryByText(/No worker has picked up this job/)).toBeNull();
    await advance(21_000);
    expect(screen.getByText(/No worker has picked up this job/)).toBeTruthy();
  });
});
