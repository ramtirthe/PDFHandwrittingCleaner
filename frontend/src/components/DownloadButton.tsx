import { useState } from 'react';
import toast from 'react-hot-toast';
import { downloadFile } from '../api/client';

interface DownloadButtonProps {
  jobId: string;
}

export default function DownloadButton({ jobId }: DownloadButtonProps) {
  const [busy, setBusy] = useState(false);

  const handleClick = async () => {
    setBusy(true);
    try {
      // The filename comes from the server's Content-Disposition header.
      const { blob, filename } = await downloadFile(jobId, 'cleaned');
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      toast.error(err instanceof Error ? `Download failed: ${err.message}` : 'Download failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <button type="button" className="btn-primary" onClick={() => void handleClick()} disabled={busy}>
      <svg
        aria-hidden="true"
        className="h-4 w-4"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
        strokeWidth={2}
      >
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3"
        />
      </svg>
      {busy ? 'Preparing…' : 'Download clean PDF'}
    </button>
  );
}
