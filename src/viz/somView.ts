/** Canvas 2D renderer for the trained self-organizing map. */
import type { ConceptToken, SomResult } from "../types";
import { hexToRgb, tokenColor } from "../palette";

export interface SomViewOptions {
  onHover?: (cell: number) => void;
  onPick?: (cell: number) => void;
}

export interface SomView {
  setResult(r: SomResult | null, tokens: ConceptToken[]): void;
  setUmatrix(on: boolean): void;
  setSelected(cell: number): void;
  setHovered(cell: number): void;
  resize(): void;
  destroy(): void;
}

const DARK_BG = "#04060c";
const EMPTY_CELL = "#070b14";

export function createSomView(
  canvas: HTMLCanvasElement,
  opts: SomViewOptions = {},
): SomView {
  const ctx = canvas.getContext("2d");

  let result: SomResult | null = null;
  let tokens: ConceptToken[] = [];
  let showUmatrix = false;
  let selected = -1;
  let hovered = -1;
  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let raf = 0;

  const colorCache: Array<[number, number, number]> = [];
  function colorFor(index: number): [number, number, number] {
    const cached = colorCache[index];
    if (cached) return cached;
    const color = hexToRgb(tokens[index]?.color ?? tokenColor(index));
    colorCache[index] = color;
    return color;
  }

  function schedule(): void {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      draw();
    });
  }

  function mapGeometry(): {
    side: number;
    ox: number;
    oy: number;
    grid: number;
    cell: number;
    gap: number;
  } {
    const side = Math.min(cssW, cssH);
    const ox = (cssW - side) / 2;
    const oy = (cssH - side) / 2;
    const grid = result ? result.grid : 32;
    const cell = side / grid;
    const gap = Math.max(0.6, Math.min(1.4, cell * 0.055));
    return { side, ox, oy, grid, cell, gap };
  }

  function draw(): void {
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.fillStyle = DARK_BG;
    ctx.fillRect(0, 0, cssW, cssH);

    const { side, ox, oy, grid, cell, gap } = mapGeometry();
    if (side <= 0) return;

    // Stage backdrop; negative space stays cinematic.
    const glow = ctx.createRadialGradient(
      ox + side / 2,
      oy + side * 0.44,
      side * 0.04,
      ox + side / 2,
      oy + side * 0.44,
      side * 0.62,
    );
    glow.addColorStop(0, "rgba(120, 90, 220, 0.10)");
    glow.addColorStop(1, "rgba(4, 6, 12, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(ox, oy, side, side);

    const cells = grid * grid;
    const inner = Math.max(1, cell - gap);

    if (!result || result.counts.length < cells) {
      // Empty state: a faint, readable grid.
      for (let y = 0; y < grid; y++) {
        for (let x = 0; x < grid; x++) {
          ctx.fillStyle =
            (x + y) % 2 === 0
              ? "rgba(110, 231, 255, 0.030)"
              : "rgba(167, 139, 250, 0.020)";
          ctx.fillRect(ox + x * cell + gap / 2, oy + y * cell + gap / 2, inner, inner);
        }
      }
      ctx.strokeStyle = "rgba(38, 51, 80, 0.55)";
      ctx.lineWidth = 1;
      ctx.strokeRect(ox + 0.5, oy + 0.5, side - 1, side - 1);
      return;
    }

    let maxCount = 1;
    for (let i = 0; i < cells; i++) {
      if (result.counts[i] > maxCount) maxCount = result.counts[i];
    }

    for (let y = 0; y < grid; y++) {
      for (let x = 0; x < grid; x++) {
        const cellIndex = y * grid + x;
        const px = ox + x * cell + gap / 2;
        const py = oy + y * cell + gap / 2;
        const count = result.counts[cellIndex];

        if (count === 0) {
          ctx.fillStyle = EMPTY_CELL;
          ctx.fillRect(px, py, inner, inner);
          continue;
        }

        const [r, g, b] = colorFor(result.dominant[cellIndex]);
        const hit = Math.sqrt(count / maxCount);
        const purity = Math.max(0, Math.min(1, result.purity[cellIndex]));
        // Sparse cells stay readable at 0.35 opacity; dense, pure areas go to
        // full opacity and gain a small white lift so they read clearly.
        const alpha = 0.35 + 0.65 * (0.45 * hit + 0.55 * purity);
        const white = 0.12 * purity;
        const rr = Math.round((r * (1 - white) + white) * 255);
        const gg = Math.round((g * (1 - white) + white) * 255);
        const bb = Math.round((b * (1 - white) + white) * 255);
        ctx.fillStyle = `rgba(${rr}, ${gg}, ${bb}, ${alpha.toFixed(3)})`;
        ctx.fillRect(px, py, inner, inner);
      }
    }

    if (showUmatrix) {
      // White luminance on top of the concept color: high distances become
      // bright ridges while the dominant hue remains readable underneath.
      for (let y = 0; y < grid; y++) {
        for (let x = 0; x < grid; x++) {
          const cellIndex = y * grid + x;
          if (result.counts[cellIndex] === 0) continue;
          const u = Math.max(0, Math.min(1, result.uMatrix[cellIndex]));
          const px = ox + x * cell + gap / 2;
          const py = oy + y * cell + gap / 2;

          // Luminance overlay: valleys darken slightly, ridges brighten.
          // Kept below ~25% so the underlying concept hue stays readable.
          ctx.fillStyle =
            u < 0.5
              ? `rgba(2, 4, 10, ${((0.5 - u) * 0.45).toFixed(3)})`
              : `rgba(240, 248, 255, ${((u - 0.5) * 0.5).toFixed(3)})`;
          ctx.fillRect(px, py, inner, inner);

          ctx.strokeStyle = `rgba(214, 236, 255, ${(0.05 + 0.6 * u).toFixed(3)})`;
          ctx.lineWidth = 0.6 + 1.3 * u;
          ctx.strokeRect(px + 0.4, py + 0.4, inner - 0.8, inner - 0.8);
        }
      }
    }

    ctx.strokeStyle = "rgba(38, 51, 80, 0.7)";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, side - 1, side - 1);

    const highlight = (index: number, color: string, width: number, blur: number): void => {
      if (index < 0 || index >= cells) return;
      const hx = ox + (index % grid) * cell;
      const hy = oy + Math.floor(index / grid) * cell;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.shadowColor = "rgba(110, 231, 255, 0.95)";
      ctx.shadowBlur = blur;
      ctx.strokeRect(hx + 0.75, hy + 0.75, cell - 1.5, cell - 1.5);
      ctx.restore();
    };

    if (hovered >= 0 && hovered !== selected) {
      highlight(hovered, "rgba(110, 231, 255, 0.95)", 1.5, 7);
    }
    if (selected >= 0) {
      highlight(selected, "#ffffff", 2, 14);
    }
  }

  function hitTest(clientX: number, clientY: number): number {
    if (!result) return -1;
    const rect = canvas.getBoundingClientRect();
    const side = Math.min(rect.width, rect.height);
    if (side <= 0) return -1;
    const ox = (rect.width - side) / 2;
    const oy = (rect.height - side) / 2;
    const x = clientX - rect.left - ox;
    const y = clientY - rect.top - oy;
    if (x < 0 || y < 0 || x >= side || y >= side) return -1;
    const grid = result.grid;
    const cell = side / grid;
    const gx = Math.floor(x / cell);
    const gy = Math.floor(y / cell);
    if (gx < 0 || gy < 0 || gx >= grid || gy >= grid) return -1;
    return gy * grid + gx;
  }

  function onPointerMove(event: PointerEvent): void {
    if (!result) return;
    const cell = hitTest(event.clientX, event.clientY);
    if (cell === hovered) return;
    hovered = cell;
    schedule();
    opts.onHover?.(cell);
  }

  function onPointerLeave(): void {
    if (hovered === -1) return;
    hovered = -1;
    schedule();
    opts.onHover?.(-1);
  }

  function onClick(event: MouseEvent): void {
    if (!result) return;
    const cell = hitTest(event.clientX, event.clientY);
    if (cell < 0) return;
    selected = cell;
    schedule();
    opts.onPick?.(cell);
  }

  function onKeyDown(event: KeyboardEvent): void {
    if (!result) return;
    const grid = result.grid;
    if (event.key === "Enter" || event.key === " ") {
      if (hovered >= 0) {
        event.preventDefault();
        selected = hovered;
        schedule();
        opts.onPick?.(hovered);
      }
      return;
    }

    let gx = hovered >= 0 ? hovered % grid : Math.floor(grid / 2);
    let gy = hovered >= 0 ? Math.floor(hovered / grid) : Math.floor(grid / 2);
    let handled = true;
    switch (event.key) {
      case "ArrowLeft":
        gx = Math.max(0, gx - 1);
        break;
      case "ArrowRight":
        gx = Math.min(grid - 1, gx + 1);
        break;
      case "ArrowUp":
        gy = Math.max(0, gy - 1);
        break;
      case "ArrowDown":
        gy = Math.min(grid - 1, gy + 1);
        break;
      case "Home":
        gx = 0;
        gy = 0;
        break;
      case "End":
        gx = grid - 1;
        gy = grid - 1;
        break;
      default:
        handled = false;
    }
    if (!handled) return;

    event.preventDefault();
    const next = gy * grid + gx;
    hovered = next;
    schedule();
    opts.onHover?.(next);
  }

  function resize(): void {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width || canvas.clientWidth || 512));
    const h = Math.max(1, Math.round(rect.height || canvas.clientHeight || 512));
    const ratio = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
    cssW = w;
    cssH = h;
    dpr = ratio;
    const backingW = Math.max(1, Math.round(w * ratio));
    const backingH = Math.max(1, Math.round(h * ratio));
    if (canvas.width !== backingW) canvas.width = backingW;
    if (canvas.height !== backingH) canvas.height = backingH;
    draw();
  }

  const resizeObserver =
    typeof ResizeObserver !== "undefined"
      ? new ResizeObserver(() => schedule())
      : null;
  resizeObserver?.observe(canvas);
  window.addEventListener("resize", resize);

  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerleave", onPointerLeave);
  canvas.addEventListener("click", onClick);
  canvas.addEventListener("keydown", onKeyDown);
  if (!canvas.hasAttribute("tabindex")) canvas.tabIndex = 0;
  if (!canvas.hasAttribute("aria-label")) {
    canvas.setAttribute("aria-label", "Self-organizing map of network neurons");
  }

  resize();

  return {
    setResult(r: SomResult | null, nextTokens: ConceptToken[]): void {
      result = r;
      tokens = nextTokens ?? [];
      colorCache.length = 0;
      selected = -1;
      hovered = -1;
      // The stage owns the placeholder overlay; hide it whenever a map exists.
      const stage = canvas.parentElement;
      if (result) stage?.classList.add("has-map");
      else stage?.classList.remove("has-map");
      schedule();
    },
    setUmatrix(on: boolean): void {
      if (on === showUmatrix) return;
      showUmatrix = on;
      schedule();
    },
    setSelected(cell: number): void {
      const cells = result ? result.grid * result.grid : 0;
      selected = cell >= 0 && cell < cells ? cell : -1;
      schedule();
    },
    setHovered(cell: number): void {
      const cells = result ? result.grid * result.grid : 0;
      hovered = cell >= 0 && cell < cells ? cell : -1;
      schedule();
    },
    resize,
    destroy(): void {
      resizeObserver?.disconnect();
      window.removeEventListener("resize", resize);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("click", onClick);
      canvas.removeEventListener("keydown", onKeyDown);
      if (raf) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
    },
  };
}
