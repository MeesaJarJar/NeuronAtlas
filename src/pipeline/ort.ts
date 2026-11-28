/**
 * ONNX Runtime Web setup, backend detection, and tensor readback.
 *
 * Importing this module configures ORT once, before any session is created.
 * The WebGPU bundle still needs the asyncify WASM runtime; Vite serves
 * `public/ort/ort-wasm-simd-threaded.asyncify.wasm` at `/ort/...`.
 */
import * as ort from "onnxruntime-web/webgpu";

export { tensorToFloat32 } from "./fp16";
export type { TensorLike } from "./fp16";

let configured = false;
let runtimeCheck: Promise<void> | null = null;

/** Absolute URL of the ORT WebGPU/asyncify runtime WASM. */
export function ortWasmUrl(): string {
  const base = import.meta.env.BASE_URL;
  const origin = typeof document !== "undefined" ? window.location.origin : "http://localhost";
  return new URL(`${base}ort/ort-wasm-simd-threaded.asyncify.wasm`, origin).href;
}

/**
 * Configure ORT's global environment. Safe to call repeatedly; call happens
 * automatically when this module is imported and again from SDPipeline's
 * constructor.
 */
export function configureOrt(): void {
  if (configured) return;
  configured = true;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.logLevel = "warning";
  if (typeof document !== "undefined") {
    // Do NOT import this with Vite's `?url`: ORT resolves the runtime itself.
    ort.env.wasm.wasmPaths = { wasm: ortWasmUrl() };
  }
}

configureOrt();

/**
 * Verify the ORT runtime file exists and give a useful error instead of ORT's
 * "expected magic word ... found 3c 21 64 6f" (Vite's index.html fallback).
 */
export function assertOrtRuntime(): Promise<void> {
  if (typeof document === "undefined") return Promise.resolve();
  if (runtimeCheck) return runtimeCheck;
  const url = ortWasmUrl();
  runtimeCheck = (async () => {
    let response: Response;
    try {
      response = await fetch(url, { method: "HEAD", cache: "no-store" });
    } catch (error) {
      throw new Error(
        `ORT WebGPU runtime could not be fetched from ${url} (${errorMessage(error)}). ` +
          'Run "npm run setup:ort" to place ort-wasm-simd-threaded.asyncify.wasm in public/ort/, then reload.',
      );
    }
    if (!response.ok) {
      throw new Error(
        `ORT WebGPU runtime is missing at ${url} (HTTP ${response.status}). ` +
          'Run "npm run setup:ort" to copy ort-wasm-simd-threaded.asyncify.wasm into public/ort/, then reload.',
      );
    }
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("text/html")) {
      // Vite's SPA fallback serves index.html for missing static files.
      throw new Error(
        `ORT WebGPU runtime at ${url} was not found (the server returned HTML). ` +
          'Run "npm run setup:ort" to copy ort-wasm-simd-threaded.asyncify.wasm into public/ort/, then reload.',
      );
    }
  })();
  return runtimeCheck;
}

/** Best-effort WebGPU detection via navigator.gpu.requestAdapter(). */
export async function detectWebGPU(): Promise<boolean> {
  type GpuLike = {
    requestAdapter(options?: { powerPreference?: "low-power" | "high-performance" }): Promise<unknown>;
  };
  const nav = globalThis.navigator as (Navigator & { gpu?: GpuLike }) | undefined;
  if (!nav?.gpu) return false;
  try {
    const adapter = await nav.gpu.requestAdapter({ powerPreference: "high-performance" });
    return adapter != null;
  } catch {
    return false;
  }
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === "string") return error;
  if (typeof error === "object" && error !== null && "message" in error) {
    const message = (error as { message?: unknown }).message;
    if (typeof message === "string") return message;
  }
  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}

export { ort };
