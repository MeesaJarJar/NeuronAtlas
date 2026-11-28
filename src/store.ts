import type { ActivationSet, SomResult, SomTargetMode, ViewMode } from "./types";

export interface AppState {
  phase: "boot" | "loading" | "ready" | "generating" | "error";
  backend: "webgpu" | "wasm" | "unknown";
  modelLoaded: boolean;
  loadFraction: number;
  loadLabel: string;
  activations: ActivationSet | null;
  /** Concept indices in selection order. `primary` is the one being visualized. */
  selected: number[];
  primary: number;
  /** -1 means all layers / auto. */
  selectedLayer: number;
  viewMode: ViewMode;
  som: SomResult | null;
  somMode: SomTargetMode;
  hoveredCell: number;
  selectedCell: number;
  status: string;
  statusKind: "idle" | "busy" | "ok" | "err";
}

type Listener = (state: AppState, changed: Set<keyof AppState>) => void;

const initialState: AppState = {
  phase: "boot",
  backend: "unknown",
  modelLoaded: false,
  loadFraction: 0,
  loadLabel: "",
  activations: null,
  selected: [],
  primary: -1,
  selectedLayer: -1,
  viewMode: "volume",
  som: null,
  somMode: "neuron",
  hoveredCell: -1,
  selectedCell: -1,
  status: "booting…",
  statusKind: "idle",
};

class Store {
  state: AppState = { ...initialState };
  private listeners = new Set<Listener>();

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    fn(this.state, new Set(Object.keys(this.state) as Array<keyof AppState>));
    return () => this.listeners.delete(fn);
  }

  set(patch: Partial<AppState>): void {
    const changed = new Set<keyof AppState>();
    for (const k of Object.keys(patch) as Array<keyof AppState>) {
      if (patch[k] !== this.state[k]) {
        (this.state as unknown as Record<string, unknown>)[k] = patch[k];
        changed.add(k);
      }
    }
    if (changed.size === 0) return;
    for (const fn of this.listeners) fn(this.state, changed);
  }

  setActivations(a: ActivationSet | null): void {
    if (!a) {
      this.set({
        activations: null,
        selected: [],
        primary: -1,
        som: null,
        selectedCell: -1,
        hoveredCell: -1,
      });
      return;
    }
    const stop = /^(a|an|the|in|on|of|at|and|or|with|to|for|is|are|by|from)$/i;
    const ranked = Array.from(a.tokens.keys())
      .filter((i) => !stop.test(a.tokens[i].text.replace(/[^\p{L}]/gu, "")))
      .sort((i, j) => (a.importance[j] ?? 0) - (a.importance[i] ?? 0));
    const pool = ranked.length ? ranked : Array.from(a.tokens.keys());
    const top = pool.slice(0, Math.min(3, pool.length));
    this.set({
      activations: a,
      selected: top,
      primary: top[0] ?? -1,
      selectedLayer: -1,
      som: null,
      selectedCell: -1,
      hoveredCell: -1,
    });
  }

  selectConcept(index: number, additive = false): void {
    const a = this.state.activations;
    if (!a || index < 0 || index >= a.tokens.length) return;
    if (additive) {
      const has = this.state.selected.includes(index);
      const selected = has
        ? this.state.selected.filter((x) => x !== index)
        : [...this.state.selected, index].slice(-8);
      this.set({ selected, primary: has ? (selected[0] ?? -1) : index });
    } else {
      this.set({ selected: [index], primary: index });
    }
  }
}

export const store = new Store();
