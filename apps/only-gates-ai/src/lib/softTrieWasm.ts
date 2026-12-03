/**
 * Browser wrapper around the C/WASM soft context trie.
 *
 * The model fetch, slot canonicalisation, and tokenizer live on the host; the
 * route, backoff, sampling, and next-token counts run in `src/soft_trie.c`.
 */

import {
  loadOnlyGatesModuleAuto,
  type BpeModel,
  type OnlyGatesWasmModule,
} from "@only-gates-ai/core";
import {
  parseBpeTokenizer,
  type BpeTokenizer,
} from "./tinyGptBpe";
import {
  canonicalizePrompt,
  controlIdsToBan,
  countSignature,
  decodeSoftTrieTokens,
  extractBindings,
  normalizeRouterText,
  unboundSlotIds,
  type SoftTrieBindings,
} from "./softTrieSlots";

export interface SoftTrieManifest {
  readonly format: string;
  readonly version: number;
  readonly model: string;
  readonly maxDepth: number;
  readonly intents: readonly string[];
  readonly defaultIntent: string;
  readonly varDefaults: Readonly<Record<string, string>>;
  readonly synonyms: Readonly<Record<string, string>>;
  readonly slotKinds: { readonly num: number; readonly id: number; readonly str: number };
  readonly stats: {
    readonly intents: number;
    readonly nodes: number;
    readonly packedBytes: number;
    readonly tokenizerBytes: number;
  };
  readonly router: {
    readonly words: number;
    readonly valAccuracy: number | null;
  };
}

export interface SoftTrieModel {
  readonly module: OnlyGatesWasmModule;
  readonly backend: "wasm" | "wasm-simd";
  readonly tokenizer: BpeTokenizer;
  readonly manifest: SoftTrieManifest;
}

export interface SoftTrieGeneration {
  readonly code: string;
  readonly intent: string;
  readonly intentIndex: number;
  readonly bindings: SoftTrieBindings;
  readonly canonical: string;
  readonly tokenCount: number;
  readonly stopped: boolean;
}

export interface SoftTrieGenerationOptions {
  readonly maxNew?: number;
  readonly seed?: number;
  readonly greedy?: boolean;
}

const fetchJson = async <T>(url: string): Promise<T> => {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`fetch failed: ${response.status} ${url}`);
  }
  return (await response.json()) as T;
};

export async function loadSoftTrieModel(base: string): Promise<SoftTrieModel> {
  const prefix = base.endsWith("/") ? base : `${base}/`;
  const manifestPromise = fetchJson<SoftTrieManifest>(`${prefix}manifest.json`);
  const tokenizerPromise = fetchJson<BpeModel>(`${prefix}tokenizer.json`).then(
    parseBpeTokenizer,
  );
  const triePromise = fetch(`${prefix}trie.bin`);
  const [{ module, backend }, manifest, tokenizer, trieResponse] =
    await Promise.all([
      loadOnlyGatesModuleAuto(),
      manifestPromise,
      tokenizerPromise,
      triePromise,
    ]);
  if (!trieResponse.ok) {
    throw new Error(
      `fetch failed: ${trieResponse.status} ${prefix}trie.bin`,
    );
  }
  const bytes = new Uint8Array(await trieResponse.arrayBuffer());
  const pointer = module._malloc(bytes.length);
  module.HEAPU8.set(bytes, pointer);
  const loaded = module._soft_trie_load(pointer, bytes.length);
  module._free(pointer);
  if (!loaded) {
    throw new Error("soft trie model failed to load (packed format mismatch)");
  }
  return { module, backend, tokenizer, manifest };
}

export function disposeSoftTrieModel(model: SoftTrieModel): void {
  model.module._soft_trie_unload();
}

export function routeSoftTrie(
  model: SoftTrieModel,
  instruction: string,
): number {
  const normalized = normalizeRouterText(
    instruction,
    model.manifest.synonyms ?? {},
  );
  const bytes = new TextEncoder().encode(`${normalized}\0`);
  const pointer = model.module._malloc(bytes.length);
  model.module.HEAPU8.set(bytes, pointer);
  const index = model.module._soft_trie_route(pointer);
  model.module._free(pointer);
  if (index < 0 || index >= model.manifest.intents.length) {
    return Math.max(
      0,
      model.manifest.intents.indexOf(model.manifest.defaultIntent),
    );
  }
  return index;
}

const allocateU16 = (
  module: OnlyGatesWasmModule,
  values: readonly number[],
): number => {
  const pointer = module._malloc(Math.max(2, values.length * 2));
  new Uint16Array(module.HEAPU8.buffer, pointer, values.length).set(values);
  return pointer;
};

const generateIds = (
  model: SoftTrieModel,
  intent: number,
  prompt: readonly number[],
  banned: readonly number[],
  maxNew: number,
  seed: number,
  greedy: boolean,
  endToken: number,
): number[] => {
  const promptPointer = allocateU16(model.module, prompt);
  const bannedPointer = allocateU16(model.module, banned);
  const outPointer = model.module._malloc(Math.max(2, maxNew * 2));
  try {
    const count = model.module._soft_trie_generate(
      intent,
      promptPointer,
      prompt.length,
      bannedPointer,
      banned.length,
      maxNew,
      seed >>> 0,
      greedy ? 1 : 0,
      endToken,
      outPointer,
      maxNew,
    );
    if (count < 0) throw new Error("soft trie generation failed");
    return Array.from(
      new Uint16Array(model.module.HEAPU8.buffer, outPointer, count),
    );
  } finally {
    model.module._free(promptPointer);
    model.module._free(bannedPointer);
    model.module._free(outPointer);
  }
};

export function generateSoftTrie(
  model: SoftTrieModel,
  instruction: string,
  options: SoftTrieGenerationOptions = {},
): SoftTrieGeneration {
  const bindings = extractBindings(instruction);
  const intentIndex = routeSoftTrie(model, instruction);
  const intent = model.manifest.intents[intentIndex] ?? model.manifest.defaultIntent;
  const canonical = canonicalizePrompt(instruction, bindings);
  const signature = countSignature(bindings);
  const prefix =
    `<|user|>Task: ${canonical}<|assistant|>` +
    `<|intent:${intent}|>${signature}`;
  const promptIds = model.tokenizer.encode(prefix);
  const endToken = model.tokenizer.idFor("<|end|>");
  if (endToken === undefined) {
    throw new Error("tokenizer is missing <|end|>");
  }
  const banned = Array.from(
    new Set([
      ...unboundSlotIds(model.tokenizer, bindings),
      ...controlIdsToBan(model.tokenizer),
    ]),
  );
  const maxNew = Math.max(1, options.maxNew ?? 160);
  const outIds = generateIds(
    model,
    intentIndex,
    promptIds,
    banned,
    maxNew,
    options.seed ?? 1337,
    options.greedy ?? true,
    endToken,
  );
  return {
    code: decodeSoftTrieTokens(
      model.tokenizer,
      outIds,
      bindings,
      model.manifest.varDefaults,
    ),
    intent,
    intentIndex,
    bindings,
    canonical,
    tokenCount: outIds.length,
    stopped: outIds.length > 0 && outIds[outIds.length - 1] === endToken,
  };
}
