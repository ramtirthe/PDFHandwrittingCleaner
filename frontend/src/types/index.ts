/** Lifecycle state of a cleaning job (mirrors backend JobState). */
export type JobStatus = 'queued' | 'processing' | 'done' | 'failed';

export interface JobProgress {
  /** Pages finished so far. */
  page: number;
  total_pages: number;
}

/** Response of GET /api/jobs/{job_id}. */
export interface JobResponse {
  job_id: string;
  status: JobStatus;
  progress: JobProgress;
  original_url: string;
  cleaned_url: string | null;
  error: string | null;
  filename: string;
  created_at: string;
  updated_at: string;
}

/** Response of POST /api/jobs. */
export interface JobCreateResponse {
  job_id: string;
  status_url: string;
}

export type FileKind = 'original' | 'cleaned';

export interface JobUrls {
  original: string | null;
  cleaned: string | null;
}
