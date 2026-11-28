import * as ort from "onnxruntime-web/webgpu";
import type { ModelManifest } from "../types";
import fixture from "../../tests/tokenizer-reference.json";

const out = document.getElementById("out")!;
const bar = document.querySelector<HTMLElement>("#bar > i")!;
const canvas = document.getElementById("img") as HTMLCanvasElement;
const lines: string[] = [];
function log(s: string) {
  lines.push(s);
  out.textContent = lines.join("\n");
  console.log(s);
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function latentFromSeed(seed: number, sigma: number): Float32Array {
  const rnd = mulberry32(seed);
  const n = 4 * 64 * 64;
  const data = new Float32Array(n);
  const scale = sigma / Math.sqrt(sigma * sigma + 1);
  for (let i = 0; i < n; i += 2) {
    let u = 0;
    let v = 0;
    while (u === 0) u = rnd();
    while (v === 0) v = rnd();
    const mag = Math.sqrt(-2 * Math.log(u));
    data[i] = mag * Math.cos(2 * Math.PI * v) * scale;
    if (i + 1 < n) data[i + 1] = mag * Math.sin(2 * Math.PI * v) * scale;
  }
  return data;
}

function toF32(t: ort.Tensor): Float32Array {
  const d = t.data as unknown;
  if (d instanceof Float32Array) return d;
  const name = (d as unknown as { constructor?: { name?: string } })?.constructor?.name;
  if (name === "Float16Array") return Float32Array.from(d as ArrayLike<number>);
  if (d instanceof Uint16Array) {
    const f = new Float32Array(d.length);
    for (let i = 0; i < d.length; i++) {
      const h = d[i];
      const s = (h & 0x8000) >> 15;
      const e = (h & 0x7c00) >> 10;
      const m = h & 0x03ff;
      f[i] = e === 0 ? (m ? (s ? -1 : 1) * (m / 1024) * 2 ** -14 : s ? -0 : 0) : e === 31 ? (m ? NaN : s ? -Infinity : Infinity) : (s ? -1 : 1) * (1 + m / 1024) * 2 ** (e - 15);
    }
    return f;
  }
  return new Float32Array(d as ArrayLike<number>);
}

async function fetchBytes(url: string, total: number, label: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} → HTTP ${res.status}`);
  const reader = res.body!.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (performance.now() - last > 250) {
      last = performance.now();
      log(`${label} ${(loaded / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB`);
      bar.style.width = `${((loaded / total) * 100).toFixed(1)}%`;
    }
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return merged.buffer;
}

(window as unknown as Record<string, unknown>).__fullProbe = (async () => {
  const result: Record<string, unknown> = { ok: false, timings: {} };
  try {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = { wasm: new URL("/ort/ort-wasm-simd-threaded.asyncify.wasm", document.baseURI).href };
    ort.env.logLevel = "warning";

    const manifest: ModelManifest = await (await fetch("/models/manifest.json")).json();
    const case0 = fixture.cases[0];
    log(`prompt: ${case0.prompt}`);
    const ids = new Int32Array(case0.ids);

    const totals = {
      text: manifest.models.textEncoder.bytes,
      unet: manifest.models.unet.bytes,
      vae: manifest.models.vaeDecoder.bytes,
    };
    const grand = totals.text + totals.unet + totals.vae;

    const tLoad = performance.now();
    const teBuf = await fetchBytes(`/models/${manifest.models.textEncoder.path}`, totals.text, "text encoder");
    bar.style.width = "0%";
    const te = await ort.InferenceSession.create(teBuf, { executionProviders: ["webgpu"], enableMemPattern: false, enableCpuMemArena: false });
    log(`text encoder session · ${(performance.now() - tLoad).toFixed(0)} ms`);

    const tU = performance.now();
    const unetBuf = await fetchBytes(`/models/${manifest.models.unet.path}`, totals.unet, "unet");
    bar.style.width = "0%";
    const unet = await ort.InferenceSession.create(unetBuf, {
      executionProviders: ["webgpu"],
      enableMemPattern: false,
      enableCpuMemArena: false,
      extra: { session: { use_ort_model_bytes_directly: "1", use_ort_model_bytes_for_initializers: "1", disable_prepacking: "1" } },
    });
    log(`unet session · ${(performance.now() - tU).toFixed(0)} ms`);

    const tV = performance.now();
    const vaeBuf = await fetchBytes(`/models/${manifest.models.vaeDecoder.path}`, totals.vae, "vae");
    bar.style.width = "100%";
    const vae = await ort.InferenceSession.create(vaeBuf, { executionProviders: ["webgpu"], enableMemPattern: false, enableCpuMemArena: false });
    log(`vae session · ${(performance.now() - tV).toFixed(0)} ms`);
    result.loadBytes = teBuf.byteLength + unetBuf.byteLength + vaeBuf.byteLength;

    const t0 = performance.now();
    const teOut = await te.run({ input_ids: new ort.Tensor("int32", ids, [1, 77]) });
    const teMs = performance.now() - t0;
    const hidden = teOut[manifest.models.textEncoder.output];
    log(`text encoder ${teMs.toFixed(0)} ms · ${hidden.type} ${JSON.stringify(hidden.dims)}`);

    const sigma = manifest.pipeline.sigma;
    const latent = latentFromSeed(0, sigma);
    const feedLatent = latent; // already scaled by sigma/sqrt(sigma^2+1)
    const t1 = performance.now();
    const unetOut = await unet.run({
      sample: new ort.Tensor("float32", feedLatent, [1, 4, 64, 64]),
      timestep: new ort.Tensor("int64", BigInt64Array.from([BigInt(manifest.pipeline.timestep)]), [1]),
      encoder_hidden_states: hidden,
    });
    const unetMs = performance.now() - t1;
    log(`unet ${unetMs.toFixed(0)} ms · ${Object.keys(unetOut).length} outputs`);

    const eps = toF32(unetOut.out_sample);
    const x0 = new Float32Array(eps.length);
    // latent was already divided by sqrt(sigma^2+1); undo for the x0 formula.
    const rawScale = Math.sqrt(sigma * sigma + 1);
    for (let i = 0; i < eps.length; i++) {
      const raw = feedLatent[i] * rawScale;
      x0[i] = (raw - sigma * eps[i]) / manifest.pipeline.vaeScaling;
    }

    const t2 = performance.now();
    const vaeOut = await vae.run({ latent_sample: new ort.Tensor("float32", x0, [1, 4, 64, 64]) });
    const vaeMs = performance.now() - t2;
    const sample = vaeOut[manifest.models.vaeDecoder.output];
    log(`vae ${vaeMs.toFixed(0)} ms · ${sample.type} ${JSON.stringify(sample.dims)}`);

    const px = toF32(sample);
    const S = 512;
    const img = new ImageData(S, S);
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const si = y * S + x;
        for (let c = 0; c < 3; c++) {
          const v = px[c * S * S + si];
          img.data[si * 4 + c] = Math.max(0, Math.min(255, Math.round((v / 2 + 0.5) * 255)));
        }
        img.data[si * 4 + 3] = 255;
      }
    }
    const ctx = canvas.getContext("2d")!;
    ctx.putImageData(img, 0, 0);

    // attention probe sanity
    const attnKeys = manifest.layers.map((l) => l.attn).filter(Boolean) as string[];
    let present = 0;
    let rowErr = 0;
    for (const name of attnKeys) {
      const t = unetOut[name];
      if (!t) continue;
      present++;
      const d = toF32(t);
      const S2 = manifest.layers.find((l) => l.attn === name)!.res ** 2;
      let err = 0;
      for (let s = 0; s < Math.min(S2, 32); s++) {
        let sum = 0;
        for (let k = 0; k < 77; k++) sum += d[s * 77 + k];
        err = Math.max(err, Math.abs(sum - 1));
      }
      rowErr = Math.max(rowErr, err);
    }
    log(`attn probes ${present}/${attnKeys.length} · max row-sum error ${rowErr.toExponential(3)}`);

    result.timings = { textEncoder: teMs, unet: unetMs, vae: vaeMs };
    result.attnPresent = present;
    result.attnRowError = rowErr;
    result.ok = present === attnKeys.length && rowErr < 0.02;
    document.title = result.ok ? "FULL OK" : "FULL FAIL";
    log(result.ok ? "FULL PIPELINE OK" : "PIPELINE FAILED");

    await te.release();
    await unet.release();
    await vae.release();
  } catch (e) {
    result.error = String((e as Error)?.stack || e);
    log("ERROR " + e);
    document.title = "FULL FAIL";
  }
  return result;
})();
