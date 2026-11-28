/**
 * Float16 encode/decode helpers.
 *
 * ORT Web is inconsistent across browsers/builds:
 * - legacy builds return fp16 tensors as `Uint16Array` containing raw IEEE-754
 *   half bit patterns;
 * - Chrome 152+ / ORT 1.23 returns `Float16Array`, whose elements are already
 *   numeric values;
 * - fp32 tensors arrive as `Float32Array`.
 *
 * `fp16ToFloat32` only handles the raw-bit case. `tensorToFloat32` in `ort.ts`
 * dispatches between all three.
 */

/** 65536-entry half-float lookup table, built once. */
const F16_TO_F32 = buildLut();

function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const mantissa = h & 0x03ff;
  if (exp === 0) {
    // Zero or subnormal. 2^-14 * mantissa / 1024 == mantissa * 2^-24.
    return sign * mantissa * 5.960464477539063e-8;
  }
  if (exp === 31) {
    return mantissa === 0 ? sign * Infinity : NaN;
  }
  return sign * (1 + mantissa / 1024) * 2 ** (exp - 15);
}

function buildLut(): Float32Array {
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) lut[h] = halfToFloat(h);
  return lut;
}

/** Decode raw fp16 bit patterns (as returned by ORT Web in `Uint16Array`). */
export function fp16ToFloat32(bits: Uint16Array): Float32Array {
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i++) out[i] = F16_TO_F32[bits[i]];
  return out;
}

/**
 * Encode float32 values as raw fp16 bit patterns (round-to-nearest-even).
 *
 * The result is always a `Uint16Array`, which is the one input representation
 * every ORT Web build accepts for `new ort.Tensor("float16", ...)`:
 * - without `Float16Array` ORT expects raw half bits in a `Uint16Array`;
 * - with `Float16Array` (Chrome 152+ / ORT 1.23) ORT reinterprets a
 *   `Uint16Array` as half values, so the same bits are still correct.
 *
 * The manual conversion keeps input encoding deterministic across browsers;
 * `helpers.test.ts`/`steer.test.ts` compare it with `Float16Array` where
 * available.
 */
export function float32ToFp16Bits(values: Float32Array): Uint16Array {
  const out = new Uint16Array(values.length);
  const scratch = new Float32Array(1);
  const scratchBits = new Uint32Array(scratch.buffer);
  for (let i = 0; i < values.length; i++) {
    scratch[0] = values[i];
    const bits = scratchBits[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    const mantissa = bits & 0x7fffff;

    if (exponent === 0xff) {
      // Infinity, or a quiet NaN. Preserve the sign bit.
      out[i] = sign | 0x7c00 | (mantissa !== 0 ? 0x200 : 0);
      continue;
    }
    if (exponent === 0) {
      // Float32 subnormals are far below the smallest fp16 subnormal.
      out[i] = sign;
      continue;
    }

    const halfExponent = exponent - 127 + 15;
    if (halfExponent >= 31) {
      out[i] = sign | 0x7c00;
      continue;
    }
    if (halfExponent <= 0) {
      if (halfExponent < -10) {
        out[i] = sign;
        continue;
      }
      const implicit = mantissa | 0x800000;
      const shift = 14 - halfExponent;
      let halfMantissa = implicit >>> shift;
      const remainder = implicit & ((1 << shift) - 1);
      const halfway = 1 << (shift - 1);
      if (remainder > halfway || (remainder === halfway && (halfMantissa & 1) === 1)) {
        halfMantissa += 1;
      }
      // May carry into 0x0400, which is the smallest normal fp16.
      out[i] = sign | halfMantissa;
      continue;
    }

    let halfMantissa = mantissa >>> 13;
    const remainder = mantissa & 0x1fff;
    if (remainder > 0x1000 || (remainder === 0x1000 && (halfMantissa & 1) === 1)) {
      halfMantissa += 1;
    }
    if (halfMantissa === 0x400) {
      const nextExponent = halfExponent + 1;
      out[i] = nextExponent >= 31 ? sign | 0x7c00 : sign | (nextExponent << 10);
      continue;
    }
    out[i] = sign | (halfExponent << 10) | halfMantissa;
  }
  return out;
}

/** Decode a single half-float bit pattern. Mostly useful for tests. */
export function fp16BitsToNumber(bits: number): number {
  return F16_TO_F32[bits & 0xffff];
}

/** True when `value` is a `Float16Array` (not necessarily known to the TS lib). */
export function isFloat16Array(value: unknown): boolean {
  const ctor = (globalThis as { Float16Array?: unknown }).Float16Array;
  if (typeof ctor !== "function") return false;
  try {
    return value instanceof (ctor as new (...args: never[]) => object);
  } catch {
    return false;
  }
}

/** Structural subset of `ort.Tensor` needed for readback. */
export interface TensorLike {
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: unknown;
}

function constructorName(data: unknown): string | undefined {
  return (data as { constructor?: { name?: string } } | null)?.constructor?.name;
}

function describeData(data: unknown): string {
  if (data == null) return String(data);
  return constructorName(data) ?? typeof data;
}

/**
 * Read an ORT output tensor as Float32Array.
 *
 * - Float32Array: returned as-is (do not mutate; ORT owns the buffer).
 * - Float16Array (Chrome 152 + ORT 1.23): converted numerically.
 * - Uint16Array (legacy ORT fp16): decoded via the 64K lookup table.
 *
 * Cross-realm typed arrays are recognised by constructor name too.
 */
export function tensorToFloat32(tensor: TensorLike): Float32Array {
  let data: unknown;
  try {
    data = tensor.data;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(
      `Could not read tensor data for dtype "${tensor.type}" (${message}). ` +
        "Keep WebGPU outputs on the CPU (do not set preferredOutputLocation).",
    );
  }
  if (data instanceof Float32Array) return data;
  if (isFloat16Array(data) || constructorName(data) === "Float16Array") {
    return Float32Array.from(data as ArrayLike<number>);
  }
  if (data instanceof Uint16Array || constructorName(data) === "Uint16Array") {
    return fp16ToFloat32(data as Uint16Array);
  }
  if (data instanceof Float64Array || constructorName(data) === "Float64Array") {
    return Float32Array.from(data as Float64Array);
  }
  if (Array.isArray(data)) return Float32Array.from(data as number[]);
  throw new Error(
    `Unsupported tensor data (${describeData(data)}) for dtype "${tensor.type}" dims [${tensor.dims.join(", ")}].`,
  );
}
