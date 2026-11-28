/// <reference lib="webworker" />

/**
 * SOM training worker. The actual algorithm lives in `core.ts`; this file is a
 * thin message/transfer bridge so the same core can be benchmarked in Node.
 */
import type { SomRequest, SomResult } from "../types";
import { trainSomCore } from "./core";

interface TrainMessage {
  type: "train";
  req: SomRequest;
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = (event: MessageEvent) => {
  const message = event.data as TrainMessage | null;
  if (!message || message.type !== "train") return;

  try {
    const result = trainSomCore(message.req, (progress) => {
      ctx.postMessage({
        type: "progress",
        stage: progress.stage,
        fraction: progress.fraction,
      });
    });
    postDone(result);
  } catch (error) {
    ctx.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};

function postDone(result: SomResult): void {
  const transfer: ArrayBuffer[] = [];
  const seen = new Set<ArrayBuffer>();
  const add = (view: ArrayBufferView): void => {
    const buffer = view.buffer;
    if (buffer instanceof ArrayBuffer && !seen.has(buffer)) {
      seen.add(buffer);
      transfer.push(buffer);
    }
  };

  add(result.counts);
  add(result.dominant);
  add(result.purity);
  add(result.uMatrix);
  add(result.layerMix);
  add(result.cellConcepts);
  add(result.assignments);
  add(result.layerOf);
  add(result.unitOf);
  add(result.positions);

  ctx.postMessage({ type: "done", result }, transfer);
}
