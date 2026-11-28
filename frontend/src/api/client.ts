import axios, { AxiosError, type AxiosProgressEvent } from 'axios';
import type { FileKind, JobCreateResponse, JobResponse } from '../types';

export const API_BASE_URL: string = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '');

export const http = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30_000,
});

/** Errors from the API in one shape, whatever the source (HTTP, network, timeout). */
export class ApiClientError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
  }
}

interface FastApiValidationItem {
  msg: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function detailMessage(data: unknown): string | null {
  if (!isRecord(data)) return null;
  const detail = data.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const msgs = detail
      .filter((d): d is FastApiValidationItem => isRecord(d) && typeof d.msg === 'string')
      .map((d) => d.msg);
    return msgs.length ? msgs.join('; ') : null;
  }
  return null;
}

const STATUS_FALLBACK: Record<number, string> = {
  404: 'Not found',
  409: 'Not ready yet',
  413: 'File is too large',
  415: 'Only PDF files are supported',
  422: 'The PDF could not be read',
  503: 'Service temporarily unavailable',
};

export function isCancel(err: unknown): boolean {
  return axios.isCancel(err) || (err instanceof AxiosError && err.code === AxiosError.ERR_CANCELED);
}

export function normalizeError(err: unknown): ApiClientError {
  if (err instanceof ApiClientError) return err;
  if (axios.isAxiosError(err)) {
    if (isCancel(err)) return new ApiClientError('Request cancelled', null);
    const status = err.response?.status ?? null;
    if (status === null) {
      const timeout = err.code === AxiosError.ECONNABORTED || err.code === AxiosError.ETIMEDOUT;
      return new ApiClientError(
        timeout ? 'The server took too long to respond' : 'Cannot reach the server',
        null,
      );
    }
    const message =
      detailMessage(err.response?.data) ?? STATUS_FALLBACK[status] ?? `Request failed (${status})`;
    return new ApiClientError(message, status);
  }
  if (err instanceof Error) return new ApiClientError(err.message, null);
  return new ApiClientError('Unexpected error', null);
}

/** Turn a server-relative path ("/api/files/...") into an absolute URL for the browser. */
export function resolveApiUrl(path: string): string {
  return /^https?:\/\//.test(path) ? path : `${API_BASE_URL}${path}`;
}

export function fileUrl(jobId: string, kind: FileKind): string {
  return resolveApiUrl(`/api/files/${jobId}/${kind}`);
}

export async function uploadPdf(
  file: File,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal,
): Promise<JobCreateResponse> {
  const form = new FormData();
  form.append('file', file);
  try {
    const { data } = await http.post<JobCreateResponse>('/api/jobs', form, {
      signal,
      timeout: 0, // large uploads on slow links must not time out
      onUploadProgress: (e: AxiosProgressEvent) => {
        if (onProgress && e.total) onProgress(Math.round((e.loaded / e.total) * 100));
      },
    });
    return data;
  } catch (err) {
    throw normalizeError(err);
  }
}

export async function getJob(jobId: string, signal?: AbortSignal): Promise<JobResponse> {
  try {
    const { data } = await http.get<JobResponse>(`/api/jobs/${jobId}`, { signal });
    return data;
  } catch (err) {
    if (isCancel(err)) throw err;
    throw normalizeError(err);
  }
}

export async function deleteJob(jobId: string): Promise<void> {
  try {
    await http.delete(`/api/jobs/${jobId}`);
  } catch (err) {
    throw normalizeError(err);
  }
}

function filenameFromDisposition(header: string | undefined, fallback: string): string {
  if (!header) return fallback;
  const star = /filename\*=UTF-8''([^;]+)/i.exec(header);
  if (star?.[1]) {
    try {
      return decodeURIComponent(star[1]);
    } catch {
      /* fall through to the plain filename */
    }
  }
  const plain = /filename="?([^";]+)"?/i.exec(header);
  return plain?.[1] ?? fallback;
}

export interface DownloadedFile {
  blob: Blob;
  filename: string;
}

export async function downloadFile(jobId: string, kind: FileKind): Promise<DownloadedFile> {
  try {
    const response = await http.get<Blob>(`/api/files/${jobId}/${kind}`, {
      params: { download: true },
      responseType: 'blob',
      timeout: 0,
    });
    const disposition: unknown = response.headers['content-disposition'];
    return {
      blob: response.data,
      filename: filenameFromDisposition(
        typeof disposition === 'string' ? disposition : undefined,
        `${kind}.pdf`,
      ),
    };
  } catch (err) {
    throw normalizeError(err);
  }
}
