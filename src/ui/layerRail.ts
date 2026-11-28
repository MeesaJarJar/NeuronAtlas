/** The 16-cell layer rail under the volume. DOM-only, no canvas. */

import type { ManifestLayer } from "../types";
import { layerColor } from "../palette";

export interface LayerRail {
  setLayers(layers: ManifestLayer[]): void;
  setActive(layer: number): void;
  setWeights(weights: Float32Array | null): void;
}

interface Chip {
  button: HTMLButtonElement;
  bar: HTMLElement;
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

export function createLayerRail(
  el: HTMLElement,
  onPick: (layer: number) => void,
): LayerRail {
  let chips: Chip[] = [];
  let active = -1;
  let weights: Float32Array | null = null;

  function applyActive(): void {
    for (let i = 0; i < chips.length; i++) {
      const on = active === i;
      chips[i].button.classList.toggle("active", on);
      chips[i].button.setAttribute("aria-pressed", on ? "true" : "false");
    }
    el.dataset.all = active < 0 ? "true" : "false";
  }

  function applyWeights(): void {
    for (let i = 0; i < chips.length; i++) {
      const bar = chips[i].bar;
      const w = weights && i < weights.length ? clamp01(weights[i]) : 0;
      bar.style.transform = `scaleX(${w.toFixed(3)})`;
      bar.style.opacity = weights ? (w > 0 ? (0.25 + 0.65 * w).toFixed(2) : "0") : "0";
    }
  }

  function setLayers(layers: ManifestLayer[]): void {
    el.textContent = "";
    chips = [];
    for (let i = 0; i < layers.length; i++) {
      const layer = layers[i];
      const button = document.createElement("button");
      button.type = "button";
      button.className = "layer-chip";
      button.dataset.layer = String(i);
      button.title = `${layer.label} · ${layer.res}×${layer.res} · ${layer.heads} heads`;
      button.setAttribute("aria-label", `Layer ${layer.label}, ${layer.res} by ${layer.res}`);

      const label = document.createElement("b");
      label.textContent = layer.label;

      const res = document.createElement("em");
      res.textContent = `${layer.res}²`;

      const bar = document.createElement("i");
      bar.className = "bar";
      bar.style.background = layerColor(i);

      button.append(label, res, bar);
      button.addEventListener("click", () => onPick(i));
      el.appendChild(button);
      chips.push({ button, bar });
    }
    if (active >= chips.length) active = -1;
    applyActive();
    applyWeights();
  }

  return {
    setLayers,

    setActive(layer: number): void {
      active =
        Number.isFinite(layer) && layer >= 0 && layer < chips.length
          ? Math.round(layer)
          : -1;
      applyActive();
    },

    setWeights(next: Float32Array | null): void {
      weights = next;
      applyWeights();
    },
  };
}
