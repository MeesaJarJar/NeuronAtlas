/**
 * Main-thread facade for SOM training.
 *
 * `buildSomRequest` copies the activation slices the map needs, so the caller's
 * ActivationSet is never mutated. `trainSom` transfers those copies to the
 * worker; requests that did not come from `buildSomRequest` are defensively
 * cloned first because their arrays may still be in use.
 */
import type {
  ActivationSet,
  SomRequest,
  SomResult,
  SomTargetMode,
} from "../types";

export interface SomProgressUpdate {
  stage: string;
  fraction: number;
}

type WorkerMessage =
  | { type: "progress"; stage: string; fraction: number }
  | { type: "done"; result: SomResult }
  | { type: "error"; message: string };

/** Requests built by us hold disposable copies and can be transferred. */
const ownedRequests = new WeakSet<SomRequest>();

export function buildSomRequest(
  activations: ActivationSet,
  mode: SomTargetMode,
): SomRequest {
  const nTokens = activations.tokens.length;
  const layers = activations.layers.map((layer) => {
    const { info } = layer;
    const data =
      mode === "neuron"
        ? layer.v.slice(0, nTokens * info.channels)
        : layer.attn.slice(0, nTokens * info.res * info.res);
    return { res: info.res, channels: info.channels, data };
  });

  const req: SomRequest = {
    mode,
    nTokens,
    grid: 26,
    epochs: 18,
    layers,
  };
  ownedRequests.add(req);
  return req;
}

export function trainSom(
  req: SomRequest,
  onProgress?: (p: SomProgressUpdate) => void,
): Promise<SomResult> {
  return new Promise<SomResult>((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL("./som.worker.ts", import.meta.url), {
        type: "module",
      });
    } catch (error) {
      reject(error instanceof Error ? error : new Error(String(error)));
      return;
    }

    let settled = false;
    const settle = (fn: () => void): void => {
      if (settled) return;
      settled = true;
      worker.onmessage = null;
      worker.onerror = null;
      worker.onmessageerror = null;
      worker.terminate();
      fn();
    };

    const owned = ownedRequests.has(req);
    ownedRequests.delete(req);

    // Transfer only when the buffers are ours; otherwise clone so the caller's
    // activation tensors survive.
    const layers = req.layers.map((layer) => ({
      res: layer.res,
      channels: layer.channels,
      data: owned ? layer.data : layer.data.slice(),
    }));
    const payload: SomRequest = {
      mode: req.mode,
      nTokens: req.nTokens,
      grid: req.grid,
      epochs: req.epochs,
      layers,
    };

    const transfer: Transferable[] = [];
    for (const layer of layers) transfer.push(layer.data.buffer as ArrayBuffer);

    worker.onmessage = (event: MessageEvent) => {
      const message = event.data as WorkerMessage;
      if (!message) return;
      if (message.type === "progress") {
        try {
          onProgress?.({ stage: message.stage, fraction: message.fraction });
        } catch {
          // A throwing progress callback must not abort training.
        }
        return;
      }
      if (message.type === "done") {
        settle(() => resolve(message.result));
        return;
      }
      if (message.type === "error") {
        settle(() => reject(new Error(message.message)));
      }
    };

    worker.onerror = (event: ErrorEvent) => {
      event.preventDefault();
      settle(() =>
        reject(new Error(event.message || "SOM worker crashed")),
      );
    };

    worker.onmessageerror = () => {
      settle(() => reject(new Error("SOM worker sent an unreadable message")));
    };

    try {
      worker.postMessage({ type: "train", req: payload }, transfer);
    } catch (error) {
      settle(() =>
        reject(error instanceof Error ? error : new Error(String(error))),
      );
    }
  });
}
