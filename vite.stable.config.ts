import { defineConfig } from "vite";

// Stable integration harness: same app, no HMR reloads while agents finish work.
export default defineConfig({
  server: {
    port: 5200,
    host: "127.0.0.1",
    hmr: false,
    watch: {
      ignored: [
        "**/public/models/**",
        "**/public/ort/**",
        "**/models/**",
        "**/scripts/.cache/**",
      ],
    },
  },
  build: { target: "esnext" },
  worker: { format: "es" },
});
