import * as ort from "onnxruntime-web/webgpu";

const out = document.getElementById("out")!;
const bar = document.querySelector<HTMLElement>("#bar > i")!;
const lines: string[] = [];
function log(s: string) {
  lines.push(s);
  out.textContent = lines.join("\n");
  console.log(s);
}

async function fetchWithProgress(url: string, total?: number): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} → HTTP ${res.status}`);
  const len = Number(res.headers.get("content-length")) || total || 0;
  if (!res.body) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (performance.now() - last > 200) {
      last = performance.now();
      bar.style.width = `${((loaded / (len || loaded)) * 100).toFixed(1)}%`;
      log(`download ${(loaded / 1048576).toFixed(0)} / ${(len / 1048576).toFixed(0)} MB`);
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

(window as unknown as Record<string, unknown>).__unetProbe = (async () => {
  const result: Record<string, unknown> = { ok: false };
  try {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = { wasm: new URL("/ort/ort-wasm-simd-threaded.asyncify.wasm", document.baseURI).href };
    ort.env.logLevel = "warning";

    const manifest = await (await fetch("/models/manifest.json")).json();
    const unet = manifest.models.unet;
    log(`manifest v${manifest.version} · ${manifest.layers.length} layers · ${unet.bytes} bytes`);

    const t0 = performance.now();
    const buf = await fetchWithProgress(`/models/${unet.path}`, unet.bytes);
    log(`fetched in ${(performance.now() - t0).toFixed(0)} ms · ${(buf.byteLength / 1048576).toFixed(0)} MB`);

    const t1 = performance.now();
    const sess = await ort.InferenceSession.create(buf, {
      executionProviders: ["webgpu"],
      enableMemPattern: false,
      enableCpuMemArena: false,
      extra: { session: { use_ort_model_bytes_directly: "1", use_ort_model_bytes_for_initializers: "1", disable_prepacking: "1" } },
    });
    log(`session created in ${(performance.now() - t1).toFixed(0)} ms`);

    const latency = new Float32Array(4 * 64 * 64);
    let s = 123456789;
    for (let i = 0; i < latency.length; i++) {
      s = (s * 1664525 + 1013904223) >>> 0;
      latency[i] = ((s / 4294967296) * 2 - 1) * 1.2;
    }
    const text = new Float32Array(77 * 1024);
    for (let i = 0; i < text.length; i++) {
      s = (s * 1664525 + 1013904223) >>> 0;
      text[i] = (s / 4294967296) * 2 - 1;
    }

    const feeds: Record<string, ort.Tensor> = {
      sample: new ort.Tensor("float32", latency, [1, 4, 64, 64]),
      timestep: new ort.Tensor("int64", BigInt64Array.from([999n]), [1]),
      encoder_hidden_states: new ort.Tensor("float32", text, [1, 77, 1024]),
    };

    log("running UNet (first run compiles WebGPU shaders)…");
    const t2 = performance.now();
    const res = await sess.run(feeds);
    const runMs = performance.now() - t2;
    log(`run ${runMs.toFixed(0)} ms · ${Object.keys(res).length} outputs`);

    const eps = res.out_sample;
    result.outSample = { type: eps.type, dims: eps.dims, ctor: (eps.data as unknown as { constructor: { name: string } }).constructor.name };
    log(`out_sample ${eps.type} ${JSON.stringify(eps.dims)} · ${(eps.data as unknown as { constructor: { name: string } }).constructor.name}`);

    const names = ["q", "k", "v"] as const;
    let probeCount = 0;
    let finite = true;
    const shapes: string[] = [];
    for (const layer of manifest.layers) {
      for (const kind of names) {
        const name = layer[kind];
        const t = res[name];
        if (!t) {
          log(`MISSING ${name}`);
          finite = false;
          continue;
        }
        probeCount++;
        if (probeCount <= 9 || probeCount === 48) {
          shapes.push(`${layer.label}.${kind} ${t.type} ${JSON.stringify(t.dims)}`);
        }
        const data = t.data as unknown as Float32Array | Uint16Array;
        // probe a few values
        for (let i = 0; i < Math.min(8, data.length); i++) {
          const v = Number(data[i]);
          if (!Number.isFinite(v)) {
            finite = false;
            log(`NON-FINITE ${name}[${i}] = ${v}`);
            break;
          }
        }
      }
    }
    log(shapes.join("\n"));
    log(`probes present: ${probeCount}/48 · finite: ${finite}`);
    result.probes = probeCount;
    result.runMs = runMs;
    result.layers = manifest.layers.map((l: any) => ({ label: l.label, res: l.res, heads: l.heads, channels: l.channels }));

    // Second run to see steady-state timing.
    const t3 = performance.now();
    const res2 = await sess.run(feeds);
    log(`second run ${(performance.now() - t3).toFixed(0)} ms · keys ${Object.keys(res2).length}`);
    result.run2Ms = performance.now() - t3;
    result.ok = probeCount === 48 && finite;

    await sess.release();
    log(result.ok ? "PROBES OK" : "PROBES FAILED");
  } catch (e) {
    result.error = String((e as Error)?.stack || e);
    log("ERROR " + e);
  }
  document.title = result.ok ? "UNET OK" : "UNET FAIL";
  result.ms = performance.now();
  return result;
})();
