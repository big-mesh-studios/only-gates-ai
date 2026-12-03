#!/usr/bin/env node
/**
 * Dev smoke test for the packed model + C/WASM trie runtime.
 *
 * Prerequisite: `node scripts/build-wasm.mjs --copy-wasm packages/only-gates-ai/wasm`
 * and `python3 experiments/soft_trie/export_web.py` have run. The expected
 * sequence in `artifacts/c-smoke.json` is produced by the Python prototype for
 * the same prompt; this script must reproduce it exactly with greedy decoding.
 */
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = resolve(import.meta.dirname, "..", "..");
const wasmDir = join(root, "packages", "only-gates-ai", "wasm");
const modelDir = join(root, "apps", "only-gates-ai", "public", "models", "soft-trie-luau");
const expected = JSON.parse(
  readFileSync(join(root, "experiments", "soft_trie", "artifacts", "c-smoke.json"), "utf8"),
);

const { default: createModule } = await import(
  pathToFileURL(join(wasmDir, "only-gates-ai.js")).href
);
const module = await createModule({
  locateFile: (file) => join(wasmDir, file),
});

const model = readFileSync(join(modelDir, "trie.bin"));
const modelPtr = module._malloc(model.length);
module.HEAPU8.set(model, modelPtr);
const loaded = module._soft_trie_load(modelPtr, model.length);
module._free(modelPtr);
if (!loaded) throw new Error("soft_trie_load failed");
console.log("loaded intents:", module._soft_trie_intent_count());

const writeU16 = (values) => {
  const ptr = module._malloc(Math.max(2, values.length * 2));
  new Uint16Array(module.HEAPU8.buffer, ptr, values.length).set(values);
  return ptr;
};

const promptPtr = writeU16(expected.promptIds);
const bannedPtr = writeU16(expected.bannedIds);
const outPtr = module._malloc(160 * 2);
const count = module._soft_trie_generate(
  expected.intentIndex,
  promptPtr,
  expected.promptIds.length,
  bannedPtr,
  expected.bannedIds.length,
  160,
  12345,
  1,
  3,
  outPtr,
  160,
);
const produced = Array.from(
  new Uint16Array(module.HEAPU8.buffer, outPtr, count),
);

const encoded = new TextEncoder().encode(expected.normalized + "\0");
const textPtr = module._malloc(encoded.length);
module.HEAPU8.set(encoded, textPtr);
const routed = module._soft_trie_route(textPtr);

module._free(textPtr);
module._free(promptPtr);
module._free(bannedPtr);
module._free(outPtr);
module._soft_trie_unload();

const same = JSON.stringify(produced) === JSON.stringify(expected.outIds);
console.log("generated:", produced.join(","));
console.log("expected: ", expected.outIds.join(","));
console.log("route:", routed, "expected:", expected.intentIndex);
console.log("match:", same && routed === expected.intentIndex ? "PASS" : "FAIL");
if (!same || routed !== expected.intentIndex) process.exitCode = 1;
