/**
 * Copies the ORT WebGPU WASM binary into public/ort so the app can set an
 * explicit wasmPaths and avoid Vite's asset-resolution edge cases.
 */
import { copyFileSync, existsSync, mkdirSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const src = resolve(root, "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm");
const dst = resolve(root, "public/ort/ort-wasm-simd-threaded.asyncify.wasm");

if (!existsSync(src)) {
  console.error(`[ort] missing ${src} — run npm install first`);
  process.exit(1);
}
mkdirSync(dirname(dst), { recursive: true });
if (!existsSync(dst) || statSync(dst).size !== statSync(src).size) {
  copyFileSync(src, dst);
  console.log(`[ort] copied wasm (${(statSync(dst).size / 1048576).toFixed(1)} MB)`);
} else {
  console.log("[ort] wasm already present");
}
