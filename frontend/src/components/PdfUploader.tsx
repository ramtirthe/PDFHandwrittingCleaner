import { useCallback, useState } from 'react';
import { ErrorCode, useDropzone, type FileRejection } from 'react-dropzone';
import toast from 'react-hot-toast';
import { uploadPdf } from '../api/client';

export const MAX_UPLOAD_MB = 50;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

interface PdfUploaderProps {
  onUploaded: (jobId: string, filename: string) => void;
  disabled?: boolean;
}

function rejectionMessage(rejection: FileRejection): string {
  const code = rejection.errors[0]?.code;
  switch (code) {
    case ErrorCode.FileInvalidType:
      return `${rejection.file.name} is not a PDF`;
    case ErrorCode.FileTooLarge:
      return `${rejection.file.name} is larger than ${MAX_UPLOAD_MB} MB`;
    case ErrorCode.TooManyFiles:
      return 'Please drop a single PDF';
    default:
      return rejection.errors[0]?.message ?? 'File rejected';
  }
}

export default function PdfUploader({ onUploaded, disabled = false }: PdfUploaderProps) {
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const busy = disabled || uploadPct !== null;

  const onDropAccepted = useCallback(
    async (files: File[]) => {
      const file = files[0];
      if (!file) return;
      setUploadPct(0);
      try {
        const { job_id } = await uploadPdf(file, setUploadPct);
        onUploaded(job_id, file.name);
      } catch (err) {
        toast.error(err instanceof Error ? `Upload rejected: ${err.message}` : 'Upload failed');
      } finally {
        setUploadPct(null);
      }
    },
    [onUploaded],
  );

  const onDropRejected = useCallback((rejections: FileRejection[]) => {
    const first = rejections[0];
    toast.error(first ? rejectionMessage(first) : 'File rejected');
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: { 'application/pdf': ['.pdf'] },
    maxSize: MAX_UPLOAD_BYTES,
    multiple: false,
    disabled: busy,
    onDropAccepted: (files) => void onDropAccepted(files),
    onDropRejected,
  });

  const stateClasses = busy
    ? 'cursor-not-allowed opacity-60 border-slate-300 dark:border-slate-700'
    : isDragActive
      ? 'border-brand-500 bg-brand-50 dark:bg-brand-500/10'
      : 'cursor-pointer border-slate-300 hover:border-brand-500 hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800/50';

  return (
    <div
      {...getRootProps({
        className: `card flex flex-col items-center justify-center gap-4 border-2 border-dashed px-6 py-16 text-center transition ${stateClasses}`,
        'aria-disabled': busy,
      })}
    >
      <input {...getInputProps()} aria-label="PDF file" />
      <svg
        aria-hidden="true"
        className="h-12 w-12 text-brand-500"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
        strokeWidth={1.5}
      >
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M12 16.5V3m0 0L7.5 7.5M12 3l4.5 4.5M3.75 15v3.75A2.25 2.25 0 006 21h12a2.25 2.25 0 002.25-2.25V15"
        />
      </svg>
      {uploadPct !== null ? (
        <div className="w-full max-w-xs">
          <p className="mb-2 text-sm font-medium">Uploading… {uploadPct}%</p>
          <div className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
            <div className="h-full bg-brand-500 transition-all" style={{ width: `${uploadPct}%` }} />
          </div>
        </div>
      ) : (
        <>
          <p className="text-lg font-semibold">
            {isDragActive ? 'Drop the PDF here' : 'Drag & drop a scanned PDF, or click to browse'}
          </p>
          <p className="text-sm text-slate-500 dark:text-slate-400">PDF up to {MAX_UPLOAD_MB} MB</p>
        </>
      )}
    </div>
  );
}
