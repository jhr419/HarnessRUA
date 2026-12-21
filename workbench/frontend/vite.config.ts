import { defineConfig } from 'vite';
import tailwindcss from '@tailwindcss/vite';

declare const process: { env: Record<string, string | undefined> };
const backend = `http://127.0.0.1:${process.env.BACKEND_PORT || 8765}`;
export default defineConfig({
  plugins: [tailwindcss()],
  esbuild: { jsx: 'automatic' },
  server: {
    proxy: { '/api': { target: backend }, '/ws': { target: backend, ws: true } },
  },
  build: { target: 'es2022', manifest: true },
});
