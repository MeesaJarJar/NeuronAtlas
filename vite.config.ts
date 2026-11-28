import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    host: "127.0.0.1",
    watch: {
      // Multi-GB model assets must never enter the watcher.
      ignored: [
        "**/public/models/**",
        "**/public/ort/**",
        "**/models/**",
        "**/scripts/.cache/**",
      ],
    },
    headers: {
      // ORT Web is run single-threaded, but these keep the door open for
      // SharedArrayBuffer-backed WASM fallbacks and avoid noisy warnings.
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "cross-origin",
    },
  },
  preview: {
    port: 4173,
    host: "127.0.0.1",
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "cross-origin",
    },
  },
  build: {
    target: "esnext",
    chunkSizeWarningLimit: 8000,
  },
  worker: {
    format: "es",
  },
});
