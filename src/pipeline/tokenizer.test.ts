// @ts-nocheck
/**
 * Tokenizer conformance test. Run with:
 *
 *   node --experimental-strip-types src/pipeline/tokenizer.test.ts
 *
 * Loads vocab.json + merges.txt from ../../public/models/tokenizer/ when both
 * exist, otherwise from the upstream HF repo. Asserts all 7 reference prompts
 * from tests/tokenizer-reference.json produce byte-identical 77-id sequences.
 *
 * Uses Node's synchronous module hooks only to resolve the extensionless
 * relative imports used by the Vite app (`../palette` -> `../palette.ts`).
 */
import { registerHooks } from "node:module";
import { readFile, access } from "node:fs/promises";

registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (error) {
      if (specifier.startsWith(".") && !specifier.endsWith(".ts")) {
        try {
          return nextResolve(`${specifier}.ts`, context);
        } catch {
          /* fall through to the original error */
        }
      }
      throw error;
    }
  },
});

const here = import.meta.url;
const HF = "https://huggingface.co/schmuell/sd-turbo-ort-web/resolve/main/tokenizer";
const localVocab = new URL("../../public/models/tokenizer/vocab.json", here);
const localMerges = new URL("../../public/models/tokenizer/merges.txt", here);

async function exists(url) {
  try {
    await access(url);
    return true;
  } catch {
    return false;
  }
}

async function loadText(url) {
  if (String(url).startsWith("http")) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
    return response.text();
  }
  return readFile(String(url).startsWith("file:") ? new URL(url) : url, "utf8");
}

const useLocal = (await exists(localVocab)) && (await exists(localMerges));
const vocabUrl = useLocal ? localVocab.href : `${HF}/vocab.json`;
const mergesUrl = useLocal ? localMerges.href : `${HF}/merges.txt`;

console.log("tokenizer test");
console.log(`  vocab:  ${vocabUrl}`);
console.log(`  merges: ${mergesUrl}`);

const [{ ClipTokenizer, contentTokens, BOS_ID, EOS_ID }, reference, vocabText, mergesText] = await Promise.all([
  import(new URL("./tokenizer.ts", here).href),
  readFile(new URL("../../tests/tokenizer-reference.json", here), "utf8").then(JSON.parse),
  loadText(vocabUrl),
  loadText(mergesUrl),
]);

const vocab = JSON.parse(vocabText);
const tokenizer = ClipTokenizer.fromJson(vocab, mergesText);

let passed = 0;
const failures = [];

function equalIds(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

reference.cases.forEach((testCase, caseIndex) => {
  const { ids, tokens } = tokenizer.encode(testCase.prompt);
  const ok = equalIds(ids, testCase.ids);
  const concepts = contentTokens(ids, tokens);
  const eos = ids.indexOf(EOS_ID);

  // Structural checks independent of the reference ids.
  const structureOk =
    ids.length === 77 &&
    ids[0] === BOS_ID &&
    eos > 0 &&
    eos === concepts.length + 1 &&
    tokens[0] === "<|startoftext|>" &&
    tokens[eos] === "<|endoftext|>" &&
    (eos + 1 >= ids.length || (tokens[eos + 1] === "<pad>" && ids[eos + 1] === 0)) &&
    concepts.every((c, i) => c.index === i + 1 && c.index > 0 && c.index < eos);

  if (ok && structureOk) {
    passed++;
    console.log(`  PASS ${caseIndex + 1}/7  ${JSON.stringify(testCase.prompt)}  (${concepts.length} concepts)`);
  } else {
    failures.push({ testCase, ids, tokens, ok, structureOk });
    console.error(`  FAIL ${caseIndex + 1}/7  ${JSON.stringify(testCase.prompt)}`);
    if (!ok) {
      const firstDiff = testCase.ids.findIndex((id, i) => id !== ids[i]);
      console.error(`    first difference at index ${firstDiff}`);
      console.error(`    expected: ${testCase.ids.slice(Math.max(0, firstDiff - 3), firstDiff + 6).join(",")}`);
      console.error(`    actual:   ${ids.slice(Math.max(0, firstDiff - 3), firstDiff + 6).join(",")}`);
    }
    if (!structureOk) console.error("    sequence structure check failed");
  }
});

// Token id 0 ("!") inside the content must not be mistaken for padding.
const bangCase = reference.cases.find((c) => c.prompt.includes("!"));
if (bangCase) {
  const { ids, tokens } = tokenizer.encode(bangCase.prompt);
  const concepts = contentTokens(ids, tokens);
  const bang = concepts.find((c) => c.id === 0 && c.text === "!");
  if (bang) {
    console.log(`  PASS literal "!" preserved at sequence index ${bang.index}`);
  } else {
    failures.push({ bangCase, ids, tokens, ok: false, structureOk: true });
    console.error('  FAIL literal "!" (id 0) was dropped as padding');
  }
}

// Token display strings should be UTF-8 text, not byte-mojibake.
const emDash = reference.cases.find((c) => c.prompt.includes("\u2014"));
if (emDash) {
  const { ids, tokens } = tokenizer.encode(emDash.prompt);
  const concepts = contentTokens(ids, tokens);
  const dash = concepts.find((c) => c.text === "\u2014");
  if (dash) {
    console.log("  PASS byte-level token decoded to real UTF-8 (em dash)");
  } else {
    failures.push({ emDash, ids, tokens, ok: false, structureOk: true });
    console.error("  FAIL byte-level token was not decoded to UTF-8");
  }
}

console.log(`\n${passed}/${reference.cases.length} reference prompts matched exactly`);

// Truncation: 77 sequence positions = BOS + 75 content + EOS.
{
  const longPrompt = Array.from({ length: 140 }, (_, i) => `word${i}`).join(" ");
  const { ids, tokens } = tokenizer.encode(longPrompt);
  const concepts = contentTokens(ids, tokens);
  const truncationOk =
    concepts.length === 75 && ids[76] === EOS_ID && ids[75] !== EOS_ID && tokens[76] === "<|endoftext|>";
  if (truncationOk) {
    console.log("  PASS truncation keeps 75 content tokens and EOS at index 76");
  } else {
    failures.push({ prompt: longPrompt, ids, tokens, ok: false, structureOk: false });
    console.error(
      `  FAIL truncation: ${concepts.length} concepts, EOS at ${ids.indexOf(EOS_ID)}, expected 75 and 76`,
    );
  }
}

if (failures.length > 0) {
  console.error(`${failures.length} failure(s)`);
  process.exitCode = 1;
} else {
  console.log("RESULT: PASS");
}
