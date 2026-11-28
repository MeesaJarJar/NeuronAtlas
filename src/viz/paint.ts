/**
 * Paintable spatial mask over the 512x512 render.
 *
 * The layer keeps a Float32Array at the selected cross-attention resolution
 * (64/32/16/8) and paints it with a soft circular brush. Painted cells are
 * mirrored onto a transparent overlay canvas so the steering region is visible
 * without touching the image or concept overlay.
 */

const SIZE = 512;
const MASK_ALPHA = 0.55;
const MIN_BRUSH = 0.01;
const MAX_BRUSH = 0.35;
const DEFAULT_COLOR = "#6ee7ff";

export interface PaintLayer {
  /** Selects the attention grid edge and clears the mask. */
  setRes(res: number): void;
  /** Token color used to draw the mask cells. */
  setColor(hex: string): void;
  /** Brush radius as a fraction of image width (0.01..0.35). */
  setBrush(fraction: number): void;
  /** Enables painting and the custom cursor ring. */
  setEnabled(on: boolean): void;
  /** Clears the mask. */
  reset(): void;
  /** Copy of the current mask, [res*res], 0..1. */
  getMask(): Float32Array;
  hasPaint(): boolean;
  /** Re-syncs the internal canvas to 512x512 after external layout changes. */
  resize(): void;
  destroy(): void;
}

export interface PaintLayerOptions {
  onPaint?: () => void;
  onCommit?: (mask: Float32Array) => void;
}

interface Point {
  /** Grid coordinates, 0..res (cell space, not cell index). */
  gx: number;
  gy: number;
  /** Normalized image coordinates, 0..1. */
  u: number;
  v: number;
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function parseHex(hex: string): [number, number, number] {
  let h = hex.trim().replace(/^#/, "");
  if (h.length === 3) {
    h = h
      .split("")
      .map((c) => c + c)
      .join("");
  }
  if (!/^[0-9a-f]{6}$/i.test(h)) return [0x6e, 0xe7, 0xff];
  const n = Number.parseInt(h, 16);
  return [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff];
}

/**
 * Creates the paint controller for an existing transparent canvas layered over
 * the render. The canvas' internal resolution is always 512x512; pointer
 * positions are normalized through its CSS box so high-DPI scaling is handled.
 */
export function createPaintLayer(
  canvas: HTMLCanvasElement,
  opts: PaintLayerOptions = {},
): PaintLayer {
  const canvasCtx = canvas.getContext("2d");
  if (!canvasCtx) throw new Error("PaintLayer requires a 2D canvas context");
  // Alias after the guard so hoisted draw helpers keep the non-null type.
  const ctx: CanvasRenderingContext2D = canvasCtx;

  canvas.width = SIZE;
  canvas.height = SIZE;

  const maskCanvas = document.createElement("canvas");
  const maskCtx = maskCanvas.getContext("2d");

  let res = 64;
  let mask = new Float32Array(res * res);
  let brush = 0.06;
  let rgb = parseHex(DEFAULT_COLOR);
  let enabled = true;
  let painted = false;
  let destroyed = false;

  let down = false;
  let pointerId: number | null = null;
  let lastGX = 0;
  let lastGY = 0;
  let cursor: { x: number; y: number } | null = null;

  let raf = 0;

  function radiusCells(): number {
    return Math.max(1, brush * res);
  }

  function radiusImage(): number {
    return brush * SIZE;
  }

  function requestDraw(): void {
    if (raf || destroyed) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      draw();
    });
  }

  /** Stamps a soft brush at grid coordinates; returns whether the mask changed. */
  function stamp(gx: number, gy: number): boolean {
    const radius = radiusCells();
    const x0 = Math.max(0, Math.floor(gx - radius - 1));
    const x1 = Math.min(res - 1, Math.ceil(gx + radius + 1));
    const y0 = Math.max(0, Math.floor(gy - radius - 1));
    const y1 = Math.min(res - 1, Math.ceil(gy + radius + 1));
    let changed = false;

    for (let y = y0; y <= y1; y++) {
      const dy = y + 0.5 - gy;
      for (let x = x0; x <= x1; x++) {
        const dx = x + 0.5 - gx;
        const d = Math.hypot(dx, dy);
        if (d >= radius) continue;
        const weight = clamp(1 - d / radius, 0, 1);
        if (weight <= 0) continue;
        const index = y * res + x;
        if (weight > mask[index]) {
          mask[index] = weight;
          changed = true;
          painted = true;
        }
      }
    }
    return changed;
  }

  /** Paints between two grid points so fast pointer moves stay continuous. */
  function stampLine(fromX: number, fromY: number, toX: number, toY: number): boolean {
    const distance = Math.hypot(toX - fromX, toY - fromY);
    const step = Math.max(0.35, radiusCells() * 0.3);
    const count = Math.max(1, Math.ceil(distance / step));
    let changed = false;
    for (let i = 1; i <= count; i++) {
      const t = i / count;
      if (stamp(fromX + (toX - fromX) * t, fromY + (toY - fromY) * t)) changed = true;
    }
    return changed;
  }

  function toPoint(event: PointerEvent): Point | null {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const u = clamp((event.clientX - rect.left) / rect.width, 0, 1);
    const v = clamp((event.clientY - rect.top) / rect.height, 0, 1);
    return { u, v, gx: u * res, gy: v * res };
  }

  function updateCursor(point: Point): void {
    cursor = { x: point.u * SIZE, y: point.v * SIZE };
  }

  function draw(): void {
    if (destroyed) return;
    if (canvas.width !== SIZE) canvas.width = SIZE;
    if (canvas.height !== SIZE) canvas.height = SIZE;

    ctx.clearRect(0, 0, SIZE, SIZE);

    if (painted && maskCtx) {
      if (maskCanvas.width !== res) maskCanvas.width = res;
      if (maskCanvas.height !== res) maskCanvas.height = res;

      const img = maskCtx.createImageData(res, res);
      const data = img.data;
      const [r, g, b] = rgb;
      for (let i = 0; i < mask.length; i++) {
        const value = mask[i];
        const offset = i * 4;
        if (value <= 0) {
          // Zero cells stay fully transparent (and black in the color channels).
          data[offset] = 0;
          data[offset + 1] = 0;
          data[offset + 2] = 0;
          data[offset + 3] = 0;
        } else {
          data[offset] = r;
          data[offset + 1] = g;
          data[offset + 2] = b;
          data[offset + 3] = Math.round(255 * MASK_ALPHA * clamp(value, 0, 1));
        }
      }
      maskCtx.putImageData(img, 0, 0);

      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(maskCanvas, 0, 0, SIZE, SIZE);
      ctx.imageSmoothingEnabled = true;
    }

    if (enabled && cursor) drawCursor(cursor.x, cursor.y);
  }

  function drawCursor(x: number, y: number): void {
    const radius = radiusImage();
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.45)";
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 1.6, 0, Math.PI * 2);
    ctx.fillStyle = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    ctx.fill();
    ctx.restore();
  }

  function releaseCapture(id: number | null): void {
    if (id === null) return;
    try {
      if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
    } catch {
      // The capture may already have been released by the browser.
    }
  }

  function endStroke(): void {
    const id = pointerId;
    // Clear state first so a synchronous lostpointercapture cannot double-commit.
    down = false;
    pointerId = null;
    releaseCapture(id);
  }

  function onPointerDown(event: PointerEvent): void {
    if (!enabled || destroyed || event.button !== 0) return;
    const point = toPoint(event);
    if (!point) return;

    event.preventDefault();
    down = true;
    pointerId = event.pointerId;
    lastGX = point.gx;
    lastGY = point.gy;
    updateCursor(point);

    try {
      canvas.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic/automation pointers may not support capture; painting still works.
    }

    if (stamp(point.gx, point.gy)) opts.onPaint?.();
    requestDraw();
  }

  function onPointerMove(event: PointerEvent): void {
    if (!enabled || destroyed) return;
    const point = toPoint(event);
    if (!point) return;

    updateCursor(point);

    if (down && pointerId === event.pointerId) {
      if (stampLine(lastGX, lastGY, point.gx, point.gy)) opts.onPaint?.();
      lastGX = point.gx;
      lastGY = point.gy;
    }
    requestDraw();
  }

  function finishPointer(event: PointerEvent, commit: boolean): void {
    if (!down || pointerId !== event.pointerId) return;
    const point = toPoint(event);
    if (point) {
      updateCursor(point);
      if (stampLine(lastGX, lastGY, point.gx, point.gy)) opts.onPaint?.();
      lastGX = point.gx;
      lastGY = point.gy;
      if (event.pointerType !== "mouse") cursor = null;
    }
    endStroke();
    if (commit) opts.onCommit?.(mask.slice());
    requestDraw();
  }

  function onPointerUp(event: PointerEvent): void {
    finishPointer(event, true);
  }

  function onPointerCancel(event: PointerEvent): void {
    if (!down || pointerId !== event.pointerId) return;
    // Cancel events may not carry a usable position; commit what is painted.
    endStroke();
    cursor = null;
    opts.onCommit?.(mask.slice());
    requestDraw();
  }

  function onPointerLeave(): void {
    if (down) return;
    cursor = null;
    requestDraw();
  }

  function onLostPointerCapture(event: PointerEvent): void {
    if (!down || pointerId !== event.pointerId) return;
    down = false;
    pointerId = null;
    opts.onCommit?.(mask.slice());
    requestDraw();
  }

  canvas.style.pointerEvents = "auto";
  canvas.style.touchAction = "none";
  canvas.classList.add("painting");

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerCancel);
  canvas.addEventListener("pointerleave", onPointerLeave);
  canvas.addEventListener("lostpointercapture", onLostPointerCapture);

  return {
    setRes(next: number): void {
      if (destroyed) return;
      const value = Number.isFinite(next) ? Math.max(1, Math.round(next)) : res;
      res = value;
      mask = new Float32Array(res * res);
      painted = false;
      endStroke();
      requestDraw();
    },

    setColor(hex: string): void {
      if (destroyed) return;
      rgb = parseHex(hex);
      requestDraw();
    },

    setBrush(fraction: number): void {
      if (destroyed) return;
      if (Number.isFinite(fraction)) brush = clamp(fraction, MIN_BRUSH, MAX_BRUSH);
      requestDraw();
    },

    setEnabled(on: boolean): void {
      if (destroyed) return;
      enabled = on;
      canvas.style.pointerEvents = on ? "auto" : "none";
      canvas.classList.toggle("painting", on);
      if (!on) {
        endStroke();
        cursor = null;
      }
      requestDraw();
    },

    reset(): void {
      if (destroyed) return;
      mask.fill(0);
      painted = false;
      endStroke();
      requestDraw();
    },

    getMask(): Float32Array {
      return mask.slice();
    },

    hasPaint(): boolean {
      return painted;
    },

    resize(): void {
      if (destroyed) return;
      if (canvas.width !== SIZE) canvas.width = SIZE;
      if (canvas.height !== SIZE) canvas.height = SIZE;
      requestDraw();
    },

    destroy(): void {
      if (destroyed) return;
      destroyed = true;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      endStroke();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerCancel);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("lostpointercapture", onLostPointerCapture);
      canvas.classList.remove("painting");
      canvas.style.pointerEvents = "none";
      canvas.style.touchAction = "";
      ctx.clearRect(0, 0, SIZE, SIZE);
      mask.fill(0);
      painted = false;
      cursor = null;
    },
  };
}
