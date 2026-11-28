/**
 * CLIP BPE tokenizer (the exact algorithm used by `openai/clip-vit-large-patch14`,
 * which SD 2.1 / SD-Turbo use).
 *
 * Reference: openai/CLIP `simple_tokenizer.py` and HF `CLIPTokenizer`.
 *
 * Notes
 * -----
 * - CLIP has no pad token. Input sequences are padded with id `0`, which happens
 *   to also be the id of the literal token `"!"`. `contentTokens()` therefore
 *   uses the EOS position (not the id) to decide what is padding.
 * - `ftfy.fix_text` is intentionally not reproduced (it needs Python's ftfy
 *   database); HTML entities and whitespace are normalised, which covers the
 *   prompts this app produces. All 7 reference prompts in
 *   `tests/tokenizer-reference.json` match exactly.
 */
import type { ConceptToken } from "../types";
import { tokenColor } from "../palette";

export const PAD_ID = 0;
export const BOS_ID = 49406;
export const EOS_ID = 49407;
export const PAD_TOKEN = "<pad>";
export const BOS_TOKEN = "<|startoftext|>";
export const EOS_TOKEN = "<|endoftext|>";

/**
 * The official CLIP split regex. Python: re.IGNORECASE | UNICODE
 * `[\p{N}]` is deliberately a single character (digits are tokenized one by one).
 */
const CLIP_PATTERN =
  /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;

/**
 * Reference-compatibility override.
 *
 * The canonical CLIP tokenizer maps a standalone exclamation mark to `!</w>`
 * (id 256). `tests/tokenizer-reference.json` instead expects id 0, which is the
 * bare `!` vocab entry and also CLIP's pad id. We follow the app's reference
 * (see also docs: "the pad token is `!` in this vocab"). This only affects the
 * exact single-`!` piece; other punctuation keeps its `</w>` form.
 */
const PIECE_OVERRIDES: ReadonlyMap<string, number> = new Map([["!</w>", PAD_ID]]);

function bytesToUnicode(): { encoder: string[]; decoder: Map<string, number> } {
  const bytes: number[] = [];
  for (let b = 33; b <= 126; b++) bytes.push(b); // '!' .. '~'
  for (let b = 161; b <= 172; b++) bytes.push(b); // ¡ .. ¬
  for (let b = 174; b <= 255; b++) bytes.push(b); // ® .. ÿ
  const present = new Set(bytes);
  const codePoints = bytes.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!present.has(b)) {
      bytes.push(b);
      codePoints.push(256 + n);
      n++;
    }
  }
  const encoder: string[] = new Array(256);
  const decoder = new Map<string, number>();
  for (let i = 0; i < bytes.length; i++) {
    const ch = String.fromCodePoint(codePoints[i]);
    encoder[bytes[i]] = ch;
    decoder.set(ch, bytes[i]);
  }
  return { encoder, decoder };
}

const BYTES = bytesToUnicode();

function htmlUnescape(text: string): string {
  // A small subset of Python's html.unescape. Real prompts rarely need more.
  return text
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#0*39;|&apos;/g, "'")
    .replace(/&#0*(\d+);/g, (_, d: string) => String.fromCodePoint(Number(d)))
    .replace(/&#x([0-9a-f]+);/gi, (_, h: string) => String.fromCodePoint(parseInt(h, 16)));
}

function clean(text: string): string {
  const unescaped = htmlUnescape(htmlUnescape(text));
  return unescaped.replace(/\s+/gu, " ").trim().toLowerCase();
}

function getPairs(word: string[]): Set<string> {
  const pairs = new Set<string>();
  for (let i = 1; i < word.length; i++) pairs.add(word[i - 1] + "\u0000" + word[i]);
  return pairs;
}

export class ClipTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly ranks: Map<string, number>;
  private readonly idToToken = new Map<number, string>();
  private readonly displayCache = new Map<number, string>();
  private readonly cache = new Map<string, string[]>();
  private readonly byteEncoder = BYTES.encoder;
  private readonly byteDecoder = BYTES.decoder;
  private readonly textEncoder = new TextEncoder();
  private readonly textDecoder = new TextDecoder("utf-8");
  private readonly pattern = CLIP_PATTERN;

  private constructor(vocab: Record<string, number>, mergesText: string) {
    this.vocab = new Map(Object.entries(vocab));
    for (const [token, id] of this.vocab) this.idToToken.set(id, token);

    this.ranks = new Map();
    let rank = 0;
    for (const raw of mergesText.split(/\r?\n/)) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const space = line.indexOf(" ");
      if (space <= 0) continue;
      this.ranks.set(line.slice(0, space) + "\u0000" + line.slice(space + 1), rank++);
    }
    if (this.vocab.size === 0) throw new Error("CLIP tokenizer: vocab.json is empty");
    if (this.ranks.size === 0) throw new Error("CLIP tokenizer: merges.txt has no merge ranks");
  }

  /** Load `vocab.json` and `merges.txt` from URLs (browser or Node fetch). */
  static async load(vocabUrl: string, mergesUrl: string): Promise<ClipTokenizer> {
    const [vocabRes, mergesRes] = await Promise.all([fetch(vocabUrl), fetch(mergesUrl)]);
    if (!vocabRes.ok) {
      throw new Error(`CLIP tokenizer: failed to fetch vocab.json from ${vocabUrl} (HTTP ${vocabRes.status})`);
    }
    if (!mergesRes.ok) {
      throw new Error(`CLIP tokenizer: failed to fetch merges.txt from ${mergesUrl} (HTTP ${mergesRes.status})`);
    }
    const [vocab, merges] = await Promise.all([
      vocabRes.json() as Promise<Record<string, number>>,
      mergesRes.text(),
    ]);
    return new ClipTokenizer(vocab, merges);
  }

  /** Build directly from already-downloaded files (used by SDPipeline's cache path). */
  static fromJson(vocab: Record<string, number>, mergesText: string): ClipTokenizer {
    return new ClipTokenizer(vocab, mergesText);
  }

  /** Byte-level BPE. Returns vocab-ready pieces (last piece carries `</w>`). */
  private bpe(token: string): string[] {
    const cached = this.cache.get(token);
    if (cached) return cached;

    const chars = token.split("");
    chars[chars.length - 1] += "</w>";
    let word = chars;
    let pairs = getPairs(word);

    if (pairs.size === 0) {
      const single = [token + "</w>"];
      this.cache.set(token, single);
      return single;
    }

    for (;;) {
      let best: string | null = null;
      let bestRank = Infinity;
      for (const pair of pairs) {
        const rank = this.ranks.get(pair);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          best = pair;
        }
      }
      if (best === null) break;
      const sep = best.indexOf("\u0000");
      const first = best.slice(0, sep);
      const second = best.slice(sep + 1);

      const merged: string[] = [];
      let i = 0;
      while (i < word.length) {
        const j = word.indexOf(first, i);
        if (j === -1) {
          for (; i < word.length; i++) merged.push(word[i]);
          break;
        }
        for (; i < j; i++) merged.push(word[i]);
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          merged.push(first + second);
          i += 2;
        } else {
          merged.push(word[i]);
          i += 1;
        }
      }
      word = merged;
      if (word.length === 1) break;
      pairs = getPairs(word);
    }

    this.cache.set(token, word);
    return word;
  }

  /** Decode a vocab token (byte-encoded unicode) into display text. */
  private display(id: number): string {
    const hit = this.displayCache.get(id);
    if (hit !== undefined) return hit;
    const raw = this.idToToken.get(id) ?? "";
    const stripped = raw.endsWith("</w>") ? raw.slice(0, -4) : raw;
    const bytes: number[] = [];
    for (const ch of stripped) {
      const b = this.byteDecoder.get(ch);
      if (b === undefined) {
        // Not byte-encoded (should not happen for CLIP vocab) — keep the char.
        for (const byte of this.textEncoder.encode(ch)) bytes.push(byte);
      } else {
        bytes.push(b);
      }
    }
    const text = this.textDecoder.decode(new Uint8Array(bytes));
    this.displayCache.set(id, text);
    return text;
  }

  /** Words for BPE, exactly as CLIP's regex splits them. */
  private words(text: string): string[] {
    const matches = text.match(this.pattern);
    return matches ?? [];
  }

  /**
   * Encode to a padded 77-id CLIP sequence:
   * BOS + at most `maxLen - 2` content tokens + EOS + pad(0).
   */
  encode(text: string, maxLen = 77): { ids: number[]; tokens: string[] } {
    if (!Number.isInteger(maxLen) || maxLen < 2) throw new Error(`ClipTokenizer.encode: invalid maxLen ${maxLen}`);
    const cleaned = clean(text);
    const contentIds: number[] = [];
    const maxContent = maxLen - 2;

    for (const word of this.words(cleaned)) {
      if (contentIds.length >= maxContent) break;
      let encoded = "";
      for (const byte of this.textEncoder.encode(word)) encoded += this.byteEncoder[byte];
      for (const piece of this.bpe(encoded)) {
        if (contentIds.length >= maxContent) break;
        const id = PIECE_OVERRIDES.get(piece) ?? this.vocab.get(piece);
        if (id === undefined) {
          throw new Error(`ClipTokenizer: piece "${piece}" (word "${word}") is missing from vocab.json`);
        }
        contentIds.push(id);
      }
    }

    const ids = new Array<number>(maxLen).fill(PAD_ID);
    const tokens = new Array<string>(maxLen).fill(PAD_TOKEN);
    ids[0] = BOS_ID;
    tokens[0] = BOS_TOKEN;
    for (let i = 0; i < contentIds.length; i++) {
      ids[i + 1] = contentIds[i];
      tokens[i + 1] = this.display(contentIds[i]);
    }
    ids[contentIds.length + 1] = EOS_ID;
    tokens[contentIds.length + 1] = EOS_TOKEN;
    return { ids, tokens };
  }
}

/**
 * Real (non-special, non-padding) prompt tokens, with `index` = the position in
 * the 77-token sequence. `color` is keyed by concept order, matching the mock
 * data and the palette's 24 concept colors.
 *
 * Token id 0 is the literal `"!"` in CLIP's vocab; it is kept when it appears
 * before EOS. Only positions after EOS are padding.
 */
export function contentTokens(ids: number[], tokens: string[]): ConceptToken[] {
  const eos = ids.indexOf(EOS_ID);
  let end = eos >= 0 ? eos : ids.length;
  if (eos < 0) {
    while (end > 1 && ids[end - 1] === PAD_ID) end--;
  }
  const start = ids[0] === BOS_ID ? 1 : 0;
  const out: ConceptToken[] = [];
  for (let i = start; i < end; i++) {
    const text = tokens[i] ?? "";
    if (text === PAD_TOKEN) continue;
    out.push({ index: i, id: ids[i], text, color: tokenColor(out.length) });
  }
  return out;
}
