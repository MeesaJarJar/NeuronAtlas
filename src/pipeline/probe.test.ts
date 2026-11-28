// @ts-nocheck
/**
 * Probe math test with synthetic tensors (no ORT runtime, no model). Run with:
 *
 *   node --experimental-strip-types src/pipeline/probe.test.ts
 *
 * Verifies the in-graph attention path: 77-way softmax output -> keep real
 * concept tokens -> per-site renormalization -> token-major storage, raw-mass
 * importance, value rows, progress/yield, and missing-output errors.
 */
import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (error) {
      if (specifier.startsWith(".")) {
        try {
          return nextResolve(`${specifier}.ts`, context);
        } catch {
          /* fall through */
        }
      }
      throw error;
    }
  },
});

const here = import.meta.url;
const { computeProbes, attentionShares } = await import(new URL("./probe.ts", here).href);

let failures = 0;
function check(name, ok, detail = "") {
  if (ok) console.log(`  PASS ${name}`);
  else {
    failures++;
    console.error(`  FAIL ${name}${detail ? ` — ${detail}` : ""}`);
  }
}

const attnName = "/down_blocks.0/attentions.0/transformer_blocks.0/attn2/SoftmaxMean_output_0";
const vName = "/down_blocks.0/attentions.0/transformer_blocks.0/attn2/to_v/MatMul_output_0";
const sites = 4; // res 2
const seq = 77;
const channels = 4;

const manifest = {
  version: 1,
  pipeline: {
    width: 512,
    height: 512,
    latent: 64,
    sigma: 14.6146,
    timestep: 999,
    vaeScaling: 0.18215,
    maxSeq: 77,
  },
  models: {
    textEncoder: { path: "a", bytes: 1, input: "input_ids", output: "last_hidden_state" },
    unet: { path: "b", bytes: 1 },
    vaeDecoder: { path: "c", bytes: 1, input: "latent_sample", output: "sample" },
    tokenizer: { vocab: "v", merges: "m" },
  },
  layers: [
    {
      index: 0,
      key: "down_blocks.0.attentions.0",
      label: "D0.0",
      block: "down",
      res: 2,
      heads: 2,
      channels,
      attn: attnName,
      attnDtype: "float32",
      v: vName,
      vdtype: "float32",
    },
  ],
};

const attn = new Float32Array(sites * seq);
const rows = [
  [0.2, 0.3],
  [0.1, 0.4],
  [0.5, 0.25],
  [0.05, 0.45],
];
rows.forEach((row, s) => {
  attn[s * seq + 1] = row[0]; // concept 0 at sequence index 1
  attn[s * seq + 2] = row[1]; // concept 1 at sequence index 2
});
const v = new Float32Array(seq * channels);
v.set([1, 2, 3, 4], 1 * channels);
v.set([5, 6, 7, 8], 2 * channels);

const ids = new Array(77).fill(0);
ids[0] = 49406;
ids[1] = 10;
ids[2] = 11;
ids[3] = 49407;
const concepts = [
  { index: 1, id: 10, text: "one", color: "#fff" },
  { index: 2, id: 11, text: "two", color: "#fff" },
];

const tensors = new Map([
  [attnName, { type: "float32", dims: [1, sites, seq], data: attn }],
  [vName, { type: "float32", dims: [1, seq, channels], data: v }],
]);

const progress = [];
const result = await computeProbes(manifest, ids, concepts, tensors, (p) => progress.push(p));
const layer = result.layers[0];

const expected = [
  [0.4, 0.6],
  [0.2, 0.8],
  [2 / 3, 1 / 3],
  [0.1, 0.9],
];
let maxError = 0;
for (let s = 0; s < sites; s++) {
  maxError = Math.max(maxError, Math.abs(layer.attn[s] + layer.attn[sites + s] - 1));
  for (let c = 0; c < 2; c++) {
    maxError = Math.max(maxError, Math.abs(layer.attn[c * sites + s] - expected[s][c]));
  }
}
check("per-site weights renormalize over real tokens", maxError < 1e-6, `max error ${maxError}`);
check("v rows copied token-major", [...layer.v].join(",") === "1,2,3,4,5,6,7,8", [...layer.v].join(","));

const importance0 = (0.2 + 0.1 + 0.5 + 0.05) / 4;
const importance1 = (0.3 + 0.4 + 0.25 + 0.45) / 4;
check(
  "importance uses raw attention mass, max-normalized",
  Math.abs(result.importance[1] - 1) < 1e-6 &&
    Math.abs(result.importance[0] - importance0 / importance1) < 1e-6,
  `${result.importance[0]}, ${result.importance[1]}`,
);

const share0 = (importance0 / (importance0 + importance1)) * 100;
check(
  "attention shares normalize raw prompt mass to 100%",
  Math.abs(result.attentionShare[0] - share0) < 1e-4 &&
    Math.abs(result.attentionShare[1] - (100 - share0)) < 1e-4,
  `${result.attentionShare[0]}, ${result.attentionShare[1]}`,
);
const zeroShares = attentionShares([0, 0]);
check("zero mass gives zero shares", zeroShares[0] === 0 && zeroShares[1] === 0);

// Optional per-head contract: [heads, sites, seq] -> [heads * nConcepts * sites].
const headManifest = structuredClone(manifest);
headManifest.layers[0].attnHeads = "heads";
headManifest.layers[0].headCount = 2;
const headData = new Float32Array(2 * sites * seq);
for (let s = 0; s < sites; s++) {
  const base = s * seq;
  headData[base + 1] = 0.2;
  headData[base + 2] = 0.8;
  headData[sites * seq + base + 1] = 0.7;
  headData[sites * seq + base + 2] = 0.3;
}
const headTensors = new Map(tensors);
headTensors.set("heads", { type: "float32", dims: [2, sites, seq], data: headData });
const headResult = await computeProbes(headManifest, ids, concepts, headTensors);
const heads = headResult.layers[0].attnHeads;
check(
  "per-head maps decode token-major per head",
  heads instanceof Float32Array &&
    heads.length === 2 * 2 * sites &&
    Math.abs(heads[0] - 0.2) < 1e-6 &&
    Math.abs(heads[sites] - 0.8) < 1e-6 &&
    Math.abs(heads[2 * sites] - 0.7) < 1e-6 &&
    Math.abs(heads[3 * sites] - 0.3) < 1e-6,
  heads ? `${heads[0]}, ${heads[sites]}, ${heads[2 * sites]}, ${heads[3 * sites]}` : "missing",
);

check(
  "progress fires once per layer",
  progress.length === 1 && progress[0].done === 1 && progress[0].total === 1,
);
check("timing is returned", Number.isFinite(result.ms) && result.ms >= 0);

// fp16 raw-bit v output (legacy Uint16Array path).
const halfOf = (x) => {
  const f = new Float32Array([x]);
  const bits = new Uint32Array(f.buffer)[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((bits & 0x7fffff) >>> 13);
};
const halfV = new Uint16Array(seq * channels);
halfV[1 * channels] = halfOf(0.5);
halfV[1 * channels + 1] = halfOf(-2);
halfV[2 * channels + 2] = halfOf(0.25);
const halfResult = await computeProbes(
  manifest,
  ids,
  concepts,
  new Map([
    [attnName, { type: "float32", dims: [1, sites, seq], data: attn }],
    [vName, { type: "float16", dims: [1, seq, channels], data: halfV }],
  ]),
);
check(
  "Uint16 fp16 v decodes",
  halfResult.layers[0].v[0] === 0.5 && halfResult.layers[0].v[1] === -2 && halfResult.layers[0].v[6] === 0.25,
  [...halfResult.layers[0].v].join(","),
);

try {
  await computeProbes(manifest, ids, concepts, new Map([[attnName, tensors.get(attnName)]]));
  check("missing v throws", false);
} catch (error) {
  const message = String(error?.message ?? error);
  check(
    "missing-output error names layer and tensor",
    message.includes("D0.0") && message.includes(vName),
    message,
  );
}

console.log(failures === 0 ? "\nRESULT: PASS" : `\nRESULT: FAIL (${failures})`);
if (failures > 0) process.exitCode = 1;
