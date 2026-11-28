// @ts-nocheck
/**
 * Pure CLIP-vision tests (no browser, no ORT, no model). Run with:
 *
 *   node --experimental-strip-types src/pipeline/vision.test.ts
 *
 * Covers the cover-crop geometry, RGBA -> normalized CHW preprocessing, fp16
 * round trips through the same encoder used for `pixel_values`, defensive
 * concept-row normalization, cosine matching/topK ordering, and the error
 * paths that do not require an ORT session.
 */
import { registerHooks } from "node:module";

// vision.ts uses bundler-style extensionless imports; teach Node to try ".ts".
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
const {
  VisionEncoder,
  coverPlacement,
  cosineSimilarity,
  imagePixelsToTensor,
  normalizeRows,
  topConcepts,
} = await import(new URL("./vision.ts", here).href);
const { float32ToFp16Bits, fp16ToFloat32 } = await import(new URL("./fp16.ts", here).href);

let failures = 0;

function check(name, condition, detail = "") {
  if (condition) {
    console.log(`  PASS ${name}`);
  } else {
    failures++;
    console.error(`  FAIL ${name}${detail ? ` — ${detail}` : ""}`);
  }
}

function close(a, b, tolerance = 1e-6) {
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return a === b;
  return Math.abs(a - b) <= tolerance;
}

function throws(name, fn, fragment) {
  try {
    fn();
    check(name, false, "did not throw");
  } catch (error) {
    const message = String(error?.message ?? error);
    check(
      name,
      message.toLowerCase().includes(String(fragment).toLowerCase()),
      `message was: ${message}`,
    );
  }
}

function solidRgba(size, r, g, b, a = 255) {
  const data = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = a;
  }
  return { data, width: size, height: size };
}

/* ───────────────────────── cover transform ───────────────────────── */

console.log("cover placement (resize shortest side + center crop)");

{
  const wide = coverPlacement(400, 200, 224);
  check(
    "400x200 -> 448x224 at (-112, 0)",
    close(wide.dw, 448) && close(wide.dh, 224) && close(wide.dx, -112) && close(wide.dy, 0),
    JSON.stringify(wide),
  );

  const tall = coverPlacement(200, 400, 224);
  check(
    "200x400 -> 224x448 at (0, -112)",
    close(tall.dw, 224) && close(tall.dh, 448) && close(tall.dx, 0) && close(tall.dy, -112),
    JSON.stringify(tall),
  );

  const square = coverPlacement(100, 100, 224);
  check(
    "100x100 -> 224x224 at (0, 0)",
    close(square.dw, 224) && close(square.dh, 224) &&
      close(square.dx, 0) && close(square.dy, 0),
    JSON.stringify(square),
  );

  const extraTall = coverPlacement(100, 300, 224);
  check(
    "shortest side (width 100) lands exactly on 224",
    close(extraTall.dw, 224) && close(extraTall.dh, 672) && close(extraTall.dy, -224),
    JSON.stringify(extraTall),
  );

  for (const [w, h] of [[400, 200], [200, 400], [333, 500], [1, 1], [17, 3]]) {
    const placement = coverPlacement(w, h, 224);
    check(
      `${w}x${h} fully covers 224x224`,
      placement.dx <= 0 && placement.dy <= 0 &&
        placement.dx + placement.dw >= 224 && placement.dy + placement.dh >= 224,
      JSON.stringify(placement),
    );
  }

  throws("rejects a zero width", () => coverPlacement(0, 100, 224), "positive");
  throws("rejects a non-finite size", () => coverPlacement(100, 100, Infinity), "positive");
}

/* ───────────────────────── pixel preprocessing ───────────────────────── */

console.log("\nRGBA -> normalized CHW");

{
  const mean = [0.5, 0.5, 0.5];
  const std = [0.25, 0.5, 0.25];
  const pixels = solidRgba(2, 255, 0, 128);
  const tensor = imagePixelsToTensor(pixels, 2, mean, std);
  const plane = 4;
  const expectedR = (255 / 255 - 0.5) / 0.25; // 2
  const expectedG = (0 / 255 - 0.5) / 0.5; // -1
  const expectedB = (128 / 255 - 0.5) / 0.25; // ~0.007843

  check("2x2 output has 12 values", tensor.length === 12, String(tensor.length));
  let layoutOk = true;
  for (let i = 0; i < plane; i++) {
    if (!close(tensor[i], expectedR, 1e-6)) layoutOk = false;
    if (!close(tensor[plane + i], expectedG, 1e-6)) layoutOk = false;
    if (!close(tensor[plane * 2 + i], expectedB, 1e-6)) layoutOk = false;
  }
  check("channel-major [R plane, G plane, B plane] values", layoutOk, Array.from(tensor).join(","));
  check("red is (1 - 0.5) / 0.25 = 2", close(tensor[0], 2));
  check("green is (0 - 0.5) / 0.5 = -1", close(tensor[plane], -1));
  check(
    "blue is (128/255 - 0.5) / 0.25",
    close(tensor[plane * 2], expectedB, 1e-7),
    String(tensor[plane * 2]),
  );

  // The real CLIP size with the OpenAI mean/std. Only checking a few samples
  // keeps the test fast while exercising the 224 (150,528-value) path.
  const clipMean = [0.48145466, 0.4578275, 0.40821073];
  const clipStd = [0.26862954, 0.26130258, 0.27577711];
  const big = imagePixelsToTensor(solidRgba(224, 10, 20, 30), 224, clipMean, clipStd);
  const bigPlane = 224 * 224;
  check("224x224 output has 3*224*224 values", big.length === bigPlane * 3, String(big.length));
  check(
    "224 channels are constant across the whole plane",
    close(big[0], (10 / 255 - clipMean[0]) / clipStd[0], 1e-7) &&
      close(big[bigPlane - 1], big[0], 1e-7) &&
      close(big[bigPlane], (20 / 255 - clipMean[1]) / clipStd[1], 1e-7) &&
      close(big[bigPlane * 2], (30 / 255 - clipMean[2]) / clipStd[2], 1e-7),
    `${big[0]}, ${big[bigPlane]}, ${big[bigPlane * 2]}`,
  );

  throws(
    "rejects a size/dimension mismatch",
    () => imagePixelsToTensor(solidRgba(2, 1, 2, 3), 3, mean, std),
    "expected a 3x3",
  );
  throws(
    "rejects a short RGBA buffer",
    () => imagePixelsToTensor({ data: new Uint8ClampedArray(3), width: 1, height: 1 }, 1, mean, std),
    "RGBA bytes",
  );
  throws(
    "rejects a zero std",
    () => imagePixelsToTensor(solidRgba(1, 1, 2, 3), 1, [0.5, 0.5, 0.5], [0.5, 0, 0.5]),
    "invalid mean/std",
  );
  throws(
    "rejects a non-finite mean",
    () => imagePixelsToTensor(solidRgba(1, 1, 2, 3), 1, [0.5, NaN, 0.5], [0.5, 0.5, 0.5]),
    "invalid mean/std",
  );
}

/* ───────────────────────── fp16 tensor input ───────────────────────── */

console.log("\nfp16 pixel_values round trip");

{
  const values = new Float32Array([
    0, 1, -1, 0.5, -0.5, 0.1, -0.3333, 12.75, 1234.5, 2 ** -24, 65504,
  ]);
  const decoded = fp16ToFloat32(float32ToFp16Bits(values));
  check("same length", decoded.length === values.length);
  let ok = true;
  for (let i = 0; i < values.length; i++) {
    const tolerance = Math.max(1e-7, Math.abs(values[i]) * 1e-3);
    if (!close(decoded[i], values[i], tolerance)) {
      ok = false;
      console.error(`    value ${i}: ${values[i]} -> ${decoded[i]}`);
    }
  }
  check("fp16 encode/decode values", ok);

  const overflow = fp16ToFloat32(float32ToFp16Bits(new Float32Array([1e10])));
  check("overflow becomes Infinity", overflow[0] === Infinity, String(overflow[0]));
  const nan = fp16ToFloat32(float32ToFp16Bits(new Float32Array([NaN])));
  check("NaN stays NaN", Number.isNaN(nan[0]), String(nan[0]));

  // This is the exact Uint16Array layout fed to `new ort.Tensor("float16", ...)`.
  const bits = float32ToFp16Bits(new Float32Array([1]));
  check("encoder returns raw half bits in a Uint16Array", bits instanceof Uint16Array && bits[0] === 0x3c00);
}

/* ───────────────────────── concept normalization ───────────────────────── */

console.log("\ndefensive concept row normalization");

{
  const rows = new Float32Array([3, 4, 0, 0, Infinity, 1, NaN, 2]);
  const zeroRows = normalizeRows(rows, 4, 2);
  check("reports three degenerate rows", zeroRows === 3, String(zeroRows));
  check("3,4 -> 0.6,0.8", close(rows[0], 0.6) && close(rows[1], 0.8), `${rows[0]},${rows[1]}`);
  check("zero row stays zero (no NaN)", rows[2] === 0 && rows[3] === 0);
  check("infinite row is zeroed", rows[4] === 0 && rows[5] === 0);
  check("NaN row is zeroed", rows[6] === 0 && rows[7] === 0);

  const unit = new Float32Array([3, 4]);
  check("normalizes to unit length", close(normalizeRows(unit, 1, 2), 0) &&
    close(Math.hypot(unit[0], unit[1]), 1));

  throws("rejects a length mismatch", () => normalizeRows(new Float32Array(3), 2, 2), "expected 2 rows");
  throws("rejects a zero row width", () => normalizeRows(new Float32Array(0), 0, 0), "positive");
}

/* ───────────────────────── cosine / topK ───────────────────────── */

console.log("\ncosine similarity");

{
  check("identical vectors score 1", close(cosineSimilarity([1, 2, 3], [1, 2, 3]), 1));
  check("orthogonal vectors score 0", close(cosineSimilarity([1, 0], [0, 1]), 0));
  check("opposite vectors score -1", close(cosineSimilarity([1, 0], [-1, 0]), -1));
  check("scale invariant", close(cosineSimilarity([2, 0], [5, 0]), 1));
  check(
    "45 degrees is 1/sqrt(2)",
    close(cosineSimilarity([1, 1], [1, 0]), Math.SQRT1_2),
    String(cosineSimilarity([1, 1], [1, 0])),
  );
  check("zero vector scores 0", close(cosineSimilarity([0, 0], [1, 0]), 0));
  throws("rejects unequal lengths", () => cosineSimilarity([1], [1, 2]), "equal lengths");
}

console.log("\ntopK cosine matching");

{
  const meta = [
    { word: "cat", tokens: ["cat</w>"], category: "animal" },
    { word: "dog", tokens: ["dog</w>"] },
    { word: "car", tokens: ["car</w>"], category: "vehicle" },
    { word: "antipode", tokens: ["anti", "pode"] },
  ];
  const vectors = new Float32Array([
    1, 0, 0,
    0.6, 0.8, 0,
    0, 1, 0,
    -1, 0, 0,
  ]);
  normalizeRows(vectors, 4, 3);
  const embedding = new Float32Array([1, 0, 0]);

  const top = topConcepts(embedding, vectors, meta, 2);
  check("topK returns exactly two concepts", top.length === 2, String(top.length));
  check("first is cat with cosine 1", top[0]?.word === "cat" && close(top[0]?.score, 1),
    JSON.stringify(top[0]));
  check("second is dog with cosine 0.6", top[1]?.word === "dog" && close(top[1]?.score, 0.6),
    JSON.stringify(top[1]));
  check("metadata is mapped through", top[0]?.category === "animal" &&
    top[1]?.tokens.length === 1 && top[1].tokens[0] === "dog</w>");
  check("missing category stays undefined", top[1]?.category === undefined);

  const all = topConcepts(embedding, vectors, meta, 99);
  check("topK larger than the bank returns all rows", all.length === 4, String(all.length));
  check(
    "scores are sorted descending",
    all.every((entry, i) => i === 0 || all[i - 1].score >= entry.score),
    all.map((entry) => `${entry.word}:${entry.score.toFixed(3)}`).join(" "),
  );
  check(
    "negative cosine ranks last",
    all[3].word === "antipode" && close(all[3].score, -1),
    JSON.stringify(all[3]),
  );

  check("topK 0 returns an empty list", topConcepts(embedding, vectors, meta, 0).length === 0);

  // Stable ties: equal scores keep concept order.
  const tieMeta = [{ word: "first", tokens: [] }, { word: "second", tokens: [] }];
  const tieVectors = new Float32Array([1, 0, 0, 1, 0, 0]);
  const tied = topConcepts(embedding, tieVectors, tieMeta, 2);
  check("ties break by concept index", tied[0].word === "first" && tied[1].word === "second",
    tied.map((entry) => entry.word).join(","));

  throws(
    "rejects a bank whose length does not match meta x dim",
    () => topConcepts(embedding, new Float32Array([1, 0]), meta, 1),
    "expected 12",
  );
  throws(
    "rejects a zero image embedding",
    () => topConcepts(new Float32Array([0, 0, 0]), vectors, meta, 1),
    "zero norm",
  );
  throws(
    "rejects a negative topK",
    () => topConcepts(embedding, vectors, meta, -1),
    "non-negative",
  );
  throws(
    "rejects an empty embedding",
    () => topConcepts(new Float32Array(0), new Float32Array(0), [], 1),
    "empty",
  );
}

/* ───────────────────────── class lifecycle (no load) ───────────────────────── */

console.log("\nencoder lifecycle before load");

{
  const encoder = new VisionEncoder();
  check("starts unloaded", encoder.loaded === false);
  check("backend starts unknown", encoder.backend === "unknown");
  check("cannot analyze before load", encoder.canAnalyze === false);

  let message = "";
  try {
    await encoder.analyze(new Blob(["not an image"]));
  } catch (error) {
    message = String(error?.message ?? error);
  }
  check(
    "analyze before load asks for load()",
    message.includes("not loaded") && message.includes("load()"),
    message,
  );

  encoder.dispose();
  check("dispose leaves it unloaded", encoder.loaded === false && encoder.canAnalyze === false);
  check("dispose resets the backend to unknown", encoder.backend === "unknown");
}

console.log("");
if (failures === 0) {
  console.log("all vision tests passed");
} else {
  console.error(`${failures} vision test failure(s)`);
  process.exitCode = 1;
}
