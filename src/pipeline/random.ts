/**
 * Deterministic latent noise for single-step SD-Turbo.
 *
 * mulberry32 + Box-Muller. The same seed always produces the same latent
 * tensor, in every browser and in Node, which is what the UI's seed control
 * promises.
 */

/** Classic 32-bit seeded PRNG. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** One standard-normal sample per call (Box-Muller, cosine branch). */
function randn(rnd: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rnd();
  while (v === 0) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Initial SD-Turbo latent, i.e. the **scaled UNet input**:
 * `randn(seed) * sigma / sqrt(sigma^2 + 1)`.
 *
 * This is not the raw noise. The Euler x0 step needs `randn * sigma`, so use
 * `x0FromLatent()` (which reconstructs it) rather than feeding this value into
 * `(latent - sigma * eps) / vaeScaling`.
 *
 * Flat fill order is row-major, so `[1,4,64,64]` is deterministic.
 */
export function latentFromSeed(
  seed: number,
  sigma: number,
  shape: readonly number[] = [1, 4, 64, 64],
): Float32Array {
  let length = 1;
  for (const dim of shape) {
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new Error(`latentFromSeed: invalid shape [${shape.join(", ")}]`);
    }
    length *= dim;
  }
  if (!Number.isFinite(sigma) || sigma < 0) {
    throw new Error(`latentFromSeed: invalid sigma ${sigma}`);
  }

  const out = new Float32Array(length);
  const scale = sigma / Math.sqrt(sigma * sigma + 1);
  const rnd = mulberry32(seed);
  for (let i = 0; i < length; i++) out[i] = randn(rnd) * scale;
  return out;
}

/**
 * Euler x0 from the scaled UNet latent and predicted eps.
 *
 * `latentScaled = z * sigma / sqrt(sigma^2 + 1)`, so the raw sample is
 * `latentScaled * sqrt(sigma^2 + 1) == z * sigma`. The denoising step is:
 *
 *     x0 = (z * sigma - sigma * eps) / vaeScaling
 *
 * (For z=1, eps=0, x0 is `sigma / vaeScaling`.)
 */
export function x0FromLatent(
  latentScaled: Float32Array,
  eps: Float32Array,
  sigma: number,
  vaeScaling: number,
): Float32Array {
  if (latentScaled.length !== eps.length) {
    throw new Error(
      `x0FromLatent: latent length ${latentScaled.length} != eps length ${eps.length}`,
    );
  }
  if (!Number.isFinite(sigma) || sigma < 0) throw new Error(`x0FromLatent: invalid sigma ${sigma}`);
  if (!Number.isFinite(vaeScaling) || vaeScaling === 0) {
    throw new Error(`x0FromLatent: invalid vaeScaling ${vaeScaling}`);
  }
  const rawScale = Math.sqrt(sigma * sigma + 1);
  const out = new Float32Array(latentScaled.length);
  for (let i = 0; i < latentScaled.length; i++) {
    // latentScaled * rawScale == raw noise (z * sigma).
    out[i] = (latentScaled[i] * rawScale - sigma * eps[i]) / vaeScaling;
  }
  return out;
}
