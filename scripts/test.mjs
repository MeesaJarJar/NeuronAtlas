/**
 * Run the pure TypeScript test files with Node's type stripping.
 *
 * These tests deliberately avoid ORT sessions and the DOM, so they can run in
 * CI without the multi-GB model assets.
 */
import { spawnSync } from "node:child_process";
import { readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const tests = [];

function walk(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (name.endsWith(".test.ts")) tests.push(path);
  }
}

walk(join(root, "src"));
tests.sort();

if (tests.length === 0) {
  console.error("No test files found under src/");
  process.exit(1);
}

for (const test of tests) {
  const label = relative(root, test).replaceAll("\\", "/");
  console.log(`\n=== ${label}`);
  const result = spawnSync(
    process.execPath,
    ["--experimental-strip-types", test],
    { cwd: root, stdio: "inherit" },
  );
  if (result.error) throw result.error;
  if (result.status !== 0) {
    console.error(`\nFAILED: ${label}`);
    process.exit(result.status ?? 1);
  }
}

console.log(`\nAll ${tests.length} test files passed.`);
