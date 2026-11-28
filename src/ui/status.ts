/** Header chips, footer status, and timing read-outs. */

import type { Timings } from "../types";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T | null;

export function setGpuBadge(backend: "webgpu" | "wasm" | "unknown", detail?: string): void {
  const el = $("gpuBadge");
  if (!el) return;
  el.classList.remove("ok", "warn", "busy");
  const label = el.querySelector("span");
  if (backend === "webgpu") {
    el.classList.add("ok");
    if (label) label.textContent = "WebGPU ready";
  } else if (backend === "wasm") {
    el.classList.add("warn");
    if (label) label.textContent = "WASM fallback";
  } else {
    if (label) label.textContent = detail ?? "WebGPU unavailable";
  }
}

export function setModelBadge(text: string, kind: "idle" | "busy" | "ok" | "err" = "idle"): void {
  const el = $("modelBadge");
  if (!el) return;
  el.textContent = text;
  el.classList.remove("busy", "ok", "warn");
  if (kind === "busy") el.classList.add("busy");
  if (kind === "ok") el.classList.add("ok");
  if (kind === "err") el.classList.add("warn");
}

export function setPerf(ms: number | null): void {
  const el = $("perfBadge");
  if (!el) return;
  el.textContent = ms == null ? "— ms" : `${Math.round(ms)} ms`;
}

export function setTimings(t: Timings | null): void {
  const el = $("timings");
  if (!el) return;
  const fmt = (x?: number) => (x == null ? "—" : `${Math.round(x)} ms`);
  el.innerHTML = "";
  for (const [label, value] of [
    ["te", t?.textEncoder],
    ["unet", t?.unet],
    ["vae", t?.vae],
    ["probe", t?.probe],
  ] as const) {
    const s = document.createElement("span");
    s.textContent = `${label} ${fmt(value)}`;
    el.appendChild(s);
  }
}

export function setStatus(text: string, kind: "idle" | "busy" | "ok" | "err" = "idle"): void {
  const el = $("statusLine");
  if (!el) return;
  el.textContent = text;
  el.className = kind === "idle" ? "" : kind;
}

export function setTokenCount(n: number): void {
  const el = $("tokenCount");
  if (el) el.textContent = `${n} token${n === 1 ? "" : "s"}`;
}

export function setOverlayLabel(text: string): void {
  const el = $("imageModeLabel");
  if (el) el.textContent = text;
}

export function setGenStatus(text: string, kind: "idle" | "busy" | "err" = "idle"): void {
  const el = $("genStatus");
  if (!el) return;
  el.textContent = text;
  el.classList.toggle("busy", kind === "busy");
  el.classList.toggle("error", kind === "err");
}

export function setWorking(on: boolean): void {
  document.getElementById("app")?.classList.toggle("working", on);
}
