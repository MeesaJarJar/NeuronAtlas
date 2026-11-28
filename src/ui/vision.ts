/**
 * Image → concepts modal.
 *
 * The panel owns its DOM and styles, and talks to the vision encoder through a
 * small structural contract so it can ship before the pipeline module lands.
 * The real `VisionEncoder` from `src/pipeline/vision.ts` is assignable to this
 * interface (same members), and `main.ts` only needs to pass it in.
 */

import type { VisionProgress, VisionResult } from "../types";
import "./vision.css";

/** Structural twin of the pipeline's VisionEncoder. */
export interface VisionEncoder {
  readonly loaded: boolean;
  readonly backend: "webgpu" | "wasm" | "unknown";
  readonly canAnalyze: boolean;
  load(onProgress?: (progress: VisionProgress) => void): Promise<void>;
  analyze(
    image: ImageBitmap | HTMLImageElement | Blob,
    topK?: number,
  ): Promise<VisionResult>;
  dispose(): void;
}

export interface VisionPanelOptions {
  encoder: VisionEncoder;
  onUsePrompt: (prompt: string) => void;
}

export interface VisionPanel {
  open(): void;
  close(): void;
  destroy(): void;
}

type Phase = "idle" | "ready" | "loading" | "analyzing" | "results" | "error";

const TOP_ROWS = 12;
const PROMPT_WORDS = 5;
const PROMPT_FLOOR = 0.8;
const TOWER_LABEL = "1.2 GB";

/* ── tiny DOM helpers ─────────────────────────────────────────────────────── */

function node<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function icon(paths: string[], viewBox = "0 0 24 24"): SVGSVGElement {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  for (const d of paths) {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.4");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.append(path);
  }
  return svg;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function errorMessage(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === "string" && error) return error;
  if (error && typeof error === "object") {
    try {
      return JSON.stringify(error);
    } catch {
      /* fall through */
    }
  }
  return "Unknown vision error.";
}

function formatChoice(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function formatMegabytes(bytes: number): string {
  return `${Math.max(0, Math.round(bytes / 1e6))}`;
}

function backendName(backend: VisionEncoder["backend"]): string {
  return backend === "unknown" ? "backend unknown" : backend;
}

/* ── panel ────────────────────────────────────────────────────────────────── */

class VisionPanelImpl implements VisionPanel {
  private readonly encoder: VisionEncoder;
  private readonly onUsePrompt: (prompt: string) => void;

  private readonly modal: HTMLDivElement;
  private readonly card: HTMLDivElement;
  private readonly closeButton: HTMLButtonElement;
  private readonly dropzone: HTMLDivElement;
  private readonly fileInput: HTMLInputElement;
  private readonly preview: HTMLImageElement;
  private readonly dropEmpty: HTMLDivElement;
  private readonly fileName: HTMLSpanElement;
  private readonly fileMeta: HTMLSpanElement;
  private readonly resetButton: HTMLButtonElement;
  private readonly right: HTMLElement;
  private readonly live: HTMLParagraphElement;
  private lastAnnouncement = "";

  private phase: Phase = "idle";
  private file: File | null = null;
  private previewUrl: string | null = null;
  private imageSize = "";
  private result: VisionResult | null = null;
  private errorText = "";
  private errorAction: "load" | "analyze" = "load";
  private notice = "";
  private progress: VisionProgress | null = null;
  private busy = false;
  private isOpen = false;
  private destroyed = false;
  private runId = 0;
  private dragDepth = 0;
  private rafId = 0;
  private previousFocus: HTMLElement | null = null;
  private previousOverflow = "";

  constructor(options: VisionPanelOptions) {
    this.encoder = options.encoder;
    this.onUsePrompt = options.onUsePrompt;

    const uid = `vision-${Math.random().toString(36).slice(2, 8)}`;

    this.modal = node("div", "vision-modal");
    this.modal.hidden = true;
    this.modal.setAttribute("role", "dialog");
    this.modal.setAttribute("aria-modal", "true");
    this.modal.setAttribute("aria-labelledby", `${uid}-title`);

    this.card = node("div", "vision-card");

    /* header */
    const head = node("header", "vision-head");
    const titleWrap = node("div", "vision-title-wrap");
    titleWrap.append(node("span", "vision-eyebrow", "openclip · image encoder"));

    const heading = node("h2", "vision-title");
    heading.id = `${uid}-title`;
    heading.append(
      document.createTextNode("IMAGE "),
      node("span", "vision-arrow", "→"),
      document.createTextNode(" CONCEPTS"),
    );
    titleWrap.append(heading, node("p", "vision-subtitle", "paired OpenCLIP ViT-H/14 · local"));

    this.closeButton = node("button", "vision-close");
    this.closeButton.type = "button";
    this.closeButton.setAttribute("aria-label", "Close image concepts");
    this.closeButton.append(node("span", "", "×"));
    head.append(titleWrap, this.closeButton);

    /* body */
    const body = node("div", "vision-body");

    const left = node("section", "vision-left");
    this.dropzone = node("div", "vision-drop");
    this.dropzone.setAttribute("role", "button");
    this.dropzone.setAttribute("tabindex", "0");
    this.dropzone.setAttribute("aria-label", "Choose an image to analyze");
    this.dropzone.setAttribute("aria-describedby", `${uid}-drop-hint`);

    this.dropEmpty = node("div", "vision-drop-empty");
    const glyph = node("div", "vision-drop-glyph");
    glyph.append(
      icon([
        "M4.5 5.5h15v13h-15z",
        "m5 15 4.2-4.2 3.4 3.4 2.3-2.3L20 16",
        "M15.6 9.2a1.15 1.15 0 1 0 2.3 0 1.15 1.15 0 1 0-2.3 0",
      ]),
    );
    const dropTitle = node("strong", "", "Drop an image");
    const dropHint = node("span", "");
    dropHint.id = `${uid}-drop-hint`;
    dropHint.textContent = "or click to browse · png, jpg, webp";
    this.dropEmpty.append(glyph, dropTitle, dropHint);

    this.preview = node("img", "vision-preview");
    this.preview.alt = "Selected image preview";
    this.preview.hidden = true;

    this.dropzone.append(this.dropEmpty, this.preview);

    this.fileInput = node("input", "vision-file-input");
    this.fileInput.type = "file";
    this.fileInput.accept = "image/*";
    this.fileInput.hidden = true;
    this.fileInput.setAttribute("aria-label", "Image file");

    const fileRow = node("div", "vision-file-row");
    const fileText = node("div", "vision-file-text");
    this.fileName = node("span", "vision-file-name", "no image selected");
    this.fileMeta = node("span", "vision-file-meta", "");
    fileText.append(this.fileName, this.fileMeta);
    this.resetButton = node("button", "vision-reset", "Choose another image");
    this.resetButton.type = "button";
    this.resetButton.hidden = true;
    fileRow.append(fileText, this.resetButton);

    const leftNote = node("p", "vision-left-note");
    leftNote.textContent =
      "Runs entirely in this tab. Images are never uploaded; the tower is cached after its first load.";

    left.append(this.dropzone, this.fileInput, fileRow, leftNote);

    this.right = node("section", "vision-right");
    this.right.setAttribute("aria-label", "Vision status and results");

    this.live = node("p", "vision-sr-only");
    this.live.setAttribute("aria-live", "polite");
    this.live.setAttribute("aria-atomic", "true");

    body.append(left, this.right);
    this.card.append(head, body, this.live);
    this.modal.append(this.card);
    document.body.append(this.modal);

    /* events */
    this.closeButton.addEventListener("click", () => this.close());
    this.modal.addEventListener("click", (event) => {
      if (event.target === this.modal) this.close();
    });
    this.dropzone.addEventListener("click", () => {
      if (!this.busy) this.fileInput.click();
    });
    this.dropzone.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      if (!this.busy) this.fileInput.click();
    });
    this.fileInput.addEventListener("change", () => {
      const file = this.fileInput.files?.[0] ?? null;
      this.fileInput.value = "";
      this.acceptFile(file);
    });
    this.resetButton.addEventListener("click", () => {
      this.fileInput.click();
    });
    this.preview.addEventListener("load", () => {
      if (!this.previewUrl || this.preview.src !== this.previewUrl) return;
      this.imageSize = `${this.preview.naturalWidth} × ${this.preview.naturalHeight}`;
      this.renderFileMeta();
    });
    this.preview.addEventListener("error", () => {
      if (!this.previewUrl) return;
      this.imageSize = "";
      this.renderFileMeta();
    });

    this.dropzone.addEventListener("dragenter", (event) => {
      event.preventDefault();
      if (this.busy) return;
      this.dragDepth++;
      this.dropzone.classList.add("dragover");
    });
    this.dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });
    this.dropzone.addEventListener("dragleave", (event) => {
      event.preventDefault();
      this.dragDepth = Math.max(0, this.dragDepth - 1);
      if (this.dragDepth === 0) this.dropzone.classList.remove("dragover");
    });
    this.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      this.dragDepth = 0;
      this.dropzone.classList.remove("dragover");
      if (this.busy) return;
      this.acceptFile(event.dataTransfer?.files?.[0] ?? null);
    });

    this.render();
  }

  open(): void {
    if (this.destroyed || this.isOpen) return;
    this.isOpen = true;
    this.previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    this.previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    this.render();
    this.modal.hidden = false;
    document.addEventListener("keydown", this.onKeydown, true);
    this.rafId = window.requestAnimationFrame(() => {
      this.rafId = 0;
      if (!this.isOpen) return;
      if (this.busy) this.closeButton.focus();
      else this.dropzone.focus();
    });
  }

  close(): void {
    if (!this.isOpen) return;
    this.isOpen = false;
    this.modal.hidden = true;
    document.removeEventListener("keydown", this.onKeydown, true);
    document.body.style.overflow = this.previousOverflow;
    const previous = this.previousFocus;
    this.previousFocus = null;
    if (previous && document.contains(previous)) previous.focus();
  }

  destroy(): void {
    if (this.destroyed) return;
    if (this.isOpen) this.close();
    this.destroyed = true;
    this.runId++;
    if (this.rafId) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    this.revokePreview();
    this.modal.remove();
  }

  /* ── state ─────────────────────────────────────────────────────────────── */

  private acceptFile(file: File | null): void {
    if (this.busy || !file) return;
    if (!file.type.startsWith("image/")) {
      this.notice = "That file is not an image. Choose a PNG, JPEG, WebP, or GIF.";
      this.render();
      return;
    }

    this.notice = "";
    this.runId++;
    this.busy = false;
    this.revokePreview();
    this.preview.removeAttribute("src");
    this.file = file;
    this.imageSize = "";
    this.result = null;
    this.errorText = "";
    this.progress = null;
    this.phase = "ready";

    const url = URL.createObjectURL(file);
    this.previewUrl = url;
    this.preview.src = url;
    this.render();

    if (this.encoder.loaded) void this.analyze();
  }

  private revokePreview(): void {
    if (this.previewUrl) {
      URL.revokeObjectURL(this.previewUrl);
      this.previewUrl = null;
    }
  }

  private renderFileMeta(): void {
    if (!this.file) {
      this.fileMeta.textContent = "";
      return;
    }
    const parts: string[] = [];
    if (this.imageSize) parts.push(this.imageSize);
    parts.push(formatChoice(this.file.size));
    this.fileMeta.textContent = parts.join(" · ");
  }

  private render(): void {
    this.preview.hidden = !this.file;
    this.dropEmpty.hidden = Boolean(this.file);
    this.dropzone.classList.toggle("has-image", Boolean(this.file));
    this.dropzone.setAttribute("aria-disabled", this.busy ? "true" : "false");
    this.dropzone.tabIndex = this.busy ? -1 : 0;
    this.card.setAttribute("aria-busy", this.busy ? "true" : "false");
    this.resetButton.disabled = this.busy;
    this.resetButton.hidden = !this.file;
    this.fileName.textContent = this.file?.name ?? "no image selected";
    this.fileName.title = this.file?.name ?? "";
    this.renderFileMeta();
    this.renderRight();
    this.announce();
  }

  private announce(): void {
    let message = "";
    switch (this.phase) {
      case "idle":
        message = "Awaiting an image.";
        break;
      case "ready":
        message = "Image selected. The vision tower is ready to load.";
        break;
      case "loading":
        message = "Loading the vision tower. Progress is shown in the panel.";
        break;
      case "analyzing":
        message = "Analyzing the image and ranking concepts.";
        break;
      case "results":
        message = `Results ready. ${this.result?.concepts?.length ?? 0} concepts ranked.`;
        break;
      case "error":
        message = "Vision error. See the error message in the panel.";
        break;
    }
    if (message && message !== this.lastAnnouncement) {
      this.live.textContent = message;
      this.lastAnnouncement = message;
    }
  }

  private scheduleRight(): void {
    if (this.rafId || this.destroyed) return;
    this.rafId = window.requestAnimationFrame(() => {
      this.rafId = 0;
      if (!this.destroyed && this.isOpen) this.renderRight();
    });
  }

  /* ── actions ───────────────────────────────────────────────────────────── */

  private async loadTower(): Promise<void> {
    if (this.busy || !this.file) return;
    this.notice = "";
    this.errorText = "";
    this.errorAction = "load";
    if (this.encoder.loaded) {
      void this.analyze();
      return;
    }

    const run = ++this.runId;
    this.busy = true;
    this.phase = "loading";
    this.progress = {
      stage: "starting vision tower",
      loaded: 0,
      total: 0,
      fraction: 0,
      cached: false,
    };
    this.render();

    try {
      await this.encoder.load((progress) => {
        if (this.destroyed || run !== this.runId) return;
        this.progress = progress;
        this.scheduleRight();
      });
      if (this.destroyed || run !== this.runId) return;
      if (!this.encoder.loaded) {
        throw new Error("The vision tower finished loading but is not available.");
      }
      this.busy = false;
      await this.analyze();
    } catch (error) {
      if (this.destroyed || run !== this.runId) return;
      this.errorText = errorMessage(error);
      this.errorAction = "load";
      this.phase = "error";
    } finally {
      if (!this.destroyed && run === this.runId) {
        this.busy = false;
        this.render();
      }
    }
  }

  private async analyze(): Promise<void> {
    if (!this.file || this.busy) return;
    if (!this.encoder.loaded) {
      this.phase = "ready";
      this.render();
      return;
    }
    if (!this.encoder.canAnalyze) {
      this.errorText =
        "The vision tower is loaded, but the concept bank is unavailable. The vision manifest may be missing.";
      this.errorAction = "load";
      this.phase = "error";
      this.render();
      return;
    }

    const run = ++this.runId;
    this.busy = true;
    this.phase = "analyzing";
    this.notice = "";
    this.errorText = "";
    this.progress = null;
    this.result = null;
    this.right.scrollTop = 0;
    this.render();

    try {
      const result = await this.encoder.analyze(this.file, TOP_ROWS);
      if (this.destroyed || run !== this.runId) return;
      this.result = result;
      this.phase = "results";
    } catch (error) {
      if (this.destroyed || run !== this.runId) return;
      this.errorText = errorMessage(error);
      this.errorAction = "analyze";
      this.phase = "error";
    } finally {
      if (!this.destroyed && run === this.runId) {
        this.busy = false;
        this.render();
      }
    }
  }

  private usePrompt(prompt: string): void {
    try {
      this.onUsePrompt(prompt);
    } finally {
      this.close();
    }
  }

  /* ── right column ─────────────────────────────────────────────────────── */

  private renderRight(): void {
    this.right.replaceChildren();

    if (this.notice) {
      const alert = node("p", "vision-notice", this.notice);
      alert.setAttribute("role", "alert");
      this.right.append(alert);
    }

    switch (this.phase) {
      case "idle":
        this.renderIdle();
        break;
      case "ready":
        this.renderReady();
        break;
      case "loading":
        this.renderLoading();
        break;
      case "analyzing":
        this.renderAnalyzing();
        break;
      case "results":
        this.renderResults();
        break;
      case "error":
        this.renderError();
        break;
    }
  }

  private renderIdle(): void {
    const box = node("div", "vision-idle");
    box.append(node("span", "vision-stage", "awaiting image"));
    box.append(node("h3", "vision-h3", "Read the image, not the pixels."));

    const copy = node("p", "vision-copy");
    copy.textContent =
      "Upload an image to retrieve concept tokens. The vision tower is a one-time ~1.2 GB download, cached locally.";
    box.append(copy);

    const steps = node("ol", "vision-steps");
    const items: Array<[string, string]> = [
      ["01", "choose an image from disk or drop one in"],
      ["02", "load the OpenCLIP tower once"],
      ["03", "rank the nearest concepts by cosine similarity"],
    ];
    for (const [index, label] of items) {
      const item = node("li");
      item.append(node("b", "", index), node("span", "", label));
      steps.append(item);
    }
    box.append(steps);

    box.append(
      node(
        "p",
        "vision-footnote",
        "Paired image/text towers · 12 concepts per image · on-device inference",
      ),
    );
    this.right.append(box);
  }

  private renderReady(): void {
    const box = node("div", "vision-idle");
    box.append(node("span", "vision-stage", "image ready"));
    box.append(node("h3", "vision-h3", "Load the vision tower."));

    const copy = node("p", "vision-copy");
    copy.textContent =
      "The vision tower is a one-time ~1.2 GB download, cached locally. It runs on-device; the image never leaves the browser.";
    box.append(copy);

    const button = node("button", "vision-btn vision-btn-primary", `Load vision tower · ${TOWER_LABEL}`);
    button.type = "button";
    button.addEventListener("click", () => void this.loadTower());
    const actions = node("div", "vision-actions-inline");
    actions.append(button);
    box.append(actions);

    const hint = node("p", "vision-footnote");
    hint.textContent = this.encoder.loaded
      ? "The tower is already cached. Analysis starts automatically."
      : "Download once, then every image is analyzed locally in seconds.";
    box.append(hint);
    this.right.append(box);
  }

  private renderLoading(): void {
    const progress = this.progress;
    const loaded = progress?.loaded ?? 0;
    const total = progress?.total ?? 0;
    const fraction =
      progress && Number.isFinite(progress.fraction) && progress.fraction > 0
        ? clamp01(progress.fraction)
        : total > 0
          ? clamp01(loaded / total)
          : 0;
    const indeterminate = !progress || (total <= 0 && fraction <= 0);
    const stage = progress?.stage?.trim() || "loading vision tower";

    const box = node("div", "vision-idle");
    const stageRow = node("div", "vision-status-row");
    stageRow.append(
      node("span", "vision-stage", progress?.cached ? "cached" : "loading"),
      node("span", "vision-spinner"),
    );
    box.append(stageRow);
    box.append(node("h3", "vision-h3", "Fetching OpenCLIP ViT-H/14."));

    const copy = node("p", "vision-copy");
    copy.textContent =
      "The paired vision tower is downloading once and will be cached by the browser. This can take a few minutes on a slow connection.";
    box.append(copy);

    const bar = node("div", `vision-progress${indeterminate ? " is-indeterminate" : ""}`);
    bar.setAttribute("role", "progressbar");
    bar.setAttribute("aria-label", "Vision tower download");
    bar.setAttribute("aria-valuemin", "0");
    bar.setAttribute("aria-valuemax", "100");
    if (!indeterminate) bar.setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
    const fill = node("i");
    fill.style.width = indeterminate ? "38%" : `${(fraction * 100).toFixed(1)}%`;
    bar.append(fill);
    box.append(bar);

    const meta = node("div", "vision-progress-meta");
    const leftMeta = node("span", "", stage);
    const rightMeta = node(
      "span",
      "vision-num",
      total > 0
        ? `${formatMegabytes(loaded)} / ${formatMegabytes(total)} MB`
        : "connecting…",
    );
    meta.append(leftMeta, rightMeta);
    box.append(meta);

    if (!indeterminate) {
      box.append(node("div", "vision-progress-pct", `${Math.round(fraction * 100)}%`));
    }

    box.append(
      node(
        "p",
        "vision-footnote",
        "Cached locally after this download · close is safe, progress continues in the background.",
      ),
    );
    this.right.append(box);
  }

  private renderAnalyzing(): void {
    const box = node("div", "vision-idle");
    const stageRow = node("div", "vision-status-row");
    stageRow.append(node("span", "vision-stage", "analyzing"), node("span", "vision-spinner"));
    box.append(stageRow);
    box.append(node("h3", "vision-h3", "Ranking concepts."));

    const copy = node("p", "vision-copy");
    copy.textContent =
      "Encoding the image, then comparing its embedding against the paired concept bank.";
    box.append(copy);

    const skeleton = node("div", "vision-skeleton");
    const widths = [92, 78, 69, 61, 54, 47];
    for (let i = 0; i < widths.length; i++) {
      const row = node("div", "vision-skeleton-row");
      const rank = node("span", "vision-skeleton-rank");
      const body = node("div", "vision-skeleton-main");
      const label = node("i");
      label.style.width = `${widths[i]}%`;
      const track = node("span");
      body.append(label, track);
      row.append(rank, body);
      skeleton.append(row);
    }
    box.append(skeleton);
    this.right.append(box);
  }

  private renderError(): void {
    const box = node("div", "vision-idle");
    box.append(
      node("span", "vision-stage is-error", this.errorAction === "load" ? "load failed" : "analysis failed"),
    );
    box.append(
      node(
        "h3",
        "vision-h3",
        this.errorAction === "load" ? "Could not load the vision tower." : "Could not analyze this image.",
      ),
    );

    const detail = node("p", "vision-error");
    detail.textContent = this.errorText || "Unknown vision error.";
    box.append(detail);

    const hint = node("p", "vision-hint");
    hint.append(
      document.createTextNode(
        this.errorAction === "load"
          ? "If the vision manifest is missing, run "
          : "If the concept bank or manifest is missing, run ",
      ),
    );
    hint.append(node("code", "", "npm run prepare:vision"));
    hint.append(document.createTextNode(" to fetch the required assets."));
    box.append(hint);

    const actions = node("div", "vision-actions-inline");
    const retry = node(
      "button",
      "vision-btn vision-btn-primary",
      this.errorAction === "load" ? "Retry load" : "Try analysis again",
    );
    retry.type = "button";
    retry.addEventListener("click", () => {
      if (this.errorAction === "load") void this.loadTower();
      else void this.analyze();
    });
    const choose = node("button", "vision-btn vision-btn-ghost", "Choose another image");
    choose.type = "button";
    choose.addEventListener("click", () => this.fileInput.click());
    actions.append(retry, choose);
    box.append(actions);

    this.right.append(box);
  }

  private renderResults(): void {
    const result = this.result;
    if (!result || !Array.isArray(result.concepts) || result.concepts.length === 0) {
      const box = node("div", "vision-idle");
      box.append(node("span", "vision-stage", "no matches"));
      box.append(node("h3", "vision-h3", "No concepts above threshold."));
      const copy = node("p", "vision-copy");
      copy.textContent = "Try another image with more recognizable subjects or lighting.";
      box.append(copy);
      const again = node("button", "vision-btn vision-btn-ghost", "Analyze again");
      again.type = "button";
      again.addEventListener("click", () => void this.analyze());
      const actions = node("div", "vision-actions-inline");
      actions.append(again);
      box.append(actions);
      this.right.append(box);
      return;
    }

    const ranked = [...result.concepts]
      .filter((concept) => concept && typeof concept.word === "string")
      .sort((a, b) => (Number(b.score) || 0) - (Number(a.score) || 0))
      .slice(0, TOP_ROWS);
    const topScore = ranked.length > 0 ? Number(ranked[0].score) || 0 : 0;
    const denominator = topScore > 0 ? topScore : 1;
    const ms = Number.isFinite(result.ms) ? Math.round(result.ms) : null;

    const head = node("div", "vision-results-head");
    const headText = node("div", "vision-results-title");
    headText.append(node("span", "vision-stage", "results"), node("h3", "vision-h3", "top concepts"));
    const metrics = node("div", "vision-metrics");
    metrics.append(node("span", "vision-badge", `${ranked.length} ranked`));
    if (ms !== null) metrics.append(node("span", "vision-badge vision-num", `${ms} ms`));
    metrics.append(node("span", "vision-badge", backendName(this.encoder.backend)));
    head.append(headText, metrics);
    this.right.append(head);

    const caption = node("p", "vision-caption");
    caption.textContent = `${this.file?.name ?? "image"} · cosine similarity · normalized to the top match`;
    this.right.append(caption);

    const list = node("ol", "vision-rows");
    for (let i = 0; i < ranked.length; i++) {
      const concept = ranked[i];
      const score = Number.isFinite(concept.score) ? concept.score : 0;
      const row = node("li", "vision-row");

      row.append(node("span", "vision-rank", String(i + 1).padStart(2, "0")));

      const main = node("div", "vision-row-main");
      const line = node("div", "vision-row-top");
      const word = node("span", "vision-word", concept.word);
      word.title = concept.word;
      line.append(word);
      if (concept.category) {
        line.append(node("span", "vision-cat", concept.category));
      }
      line.append(node("span", "vision-score vision-num", score.toFixed(3)));

      const track = node("div", "vision-track");
      const fill = node("i");
      fill.style.width = `${(clamp01(score / denominator) * 100).toFixed(1)}%`;
      track.append(fill);
      track.setAttribute("aria-hidden", "true");

      main.append(line, track);

      const tokens = node("div", "vision-tokens");
      for (const raw of Array.isArray(concept.tokens) ? concept.tokens : []) {
        if (typeof raw !== "string") continue;
        const token = raw.replace(/<\/w>$/, "");
        if (!token) continue;
        const chip = node("span", "vision-token", token);
        chip.title = raw;
        tokens.append(chip);
      }
      if (tokens.childElementCount > 0) main.append(tokens);

      row.append(main);
      list.append(row);
    }
    this.right.append(list);

    const floor = topScore > 0 ? topScore * PROMPT_FLOOR : Number.NEGATIVE_INFINITY;
    const promptWords = ranked
      .filter((concept) => concept.score >= floor)
      .slice(0, PROMPT_WORDS)
      .map((concept) => concept.word.trim())
      .filter(Boolean);
    const prompt = `a photo of ${promptWords.join(", ")}`;

    const actions = node("div", "vision-actions");
    const promptLine = node("p", "vision-prompt-preview");
    promptLine.append(node("span", "", "prompt"));
    promptLine.append(node("b", "", prompt));
    actions.append(promptLine);

    const buttons = node("div", "vision-actions-row");
    const use = node("button", "vision-btn vision-btn-primary", "Use as prompt");
    use.type = "button";
    use.disabled = promptWords.length === 0;
    use.title = prompt;
    use.addEventListener("click", () => this.usePrompt(prompt));

    const again = node("button", "vision-btn vision-btn-ghost", "Analyze again");
    again.type = "button";
    again.addEventListener("click", () => void this.analyze());

    buttons.append(use, again);
    actions.append(buttons);
    this.right.append(actions);
  }

  /* ── keyboard ─────────────────────────────────────────────────────────── */

  private readonly onKeydown = (event: KeyboardEvent): void => {
    if (!this.isOpen) return;
    if (event.key === "Escape") {
      event.preventDefault();
      this.close();
      return;
    }
    if (event.key !== "Tab") return;

    const focusables = Array.from(
      this.card.querySelectorAll<HTMLElement>(
        "button:not([disabled]), [href], input:not([disabled]), [tabindex]",
      ),
    ).filter(
      (element) =>
        element.tabIndex !== -1 &&
        !element.hidden &&
        (element.offsetWidth > 0 || element.offsetHeight > 0),
    );

    if (focusables.length === 0) {
      event.preventDefault();
      this.closeButton.focus();
      return;
    }

    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    const active = document.activeElement;
    if (event.shiftKey) {
      if (active === first || !this.modal.contains(active)) {
        event.preventDefault();
        last.focus();
      }
    } else if (active === last || !this.modal.contains(active)) {
      event.preventDefault();
      first.focus();
    }
  };
}

export function createVisionPanel(options: VisionPanelOptions): VisionPanel {
  return new VisionPanelImpl(options);
}
