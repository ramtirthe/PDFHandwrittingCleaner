import react from '@vitejs/plugin-react';
import { loadEnv } from 'vite';
import { defineConfig } from 'vitest/config';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  // In dev, the browser calls same-origin /api/* and Vite forwards it to FastAPI, the same
  // way nginx does in Docker. 127.0.0.1 is used instead of "localhost" because Node may
  // resolve localhost to IPv6 (::1), and uvicorn --host 127.0.0.1 only listens on IPv4.
  const apiProxyTarget = env.VITE_PROXY_TARGET || 'http://127.0.0.1:8001';

  return {
    plugins: [react()],
    server: {
      // Fixed ports (frontend 5174, API 8001) so this project doesn't collide with other
      // local apps on the common 5173/8000. strictPort fails loudly instead of silently
      // moving to another port while still proxying to the wrong backend.
      port: 5174,
      strictPort: true,
      proxy: {
        '/api': {
          target: apiProxyTarget,
          changeOrigin: true,
        },
      },
    },
    test: {
      environment: 'jsdom',
      include: ['src/**/*.test.{ts,tsx}'],
    },
  };
});
