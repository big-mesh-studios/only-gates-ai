/**
 * Chat Tree: in-browser lexical + Word2Bits retrieval over teacher-distilled
 * Q&A pairs. There is no transformer at inference; the "tree" is the ranked
 * set of prompt branches that lead to a retrieved answer.
 */

export interface ChatTreeManifest {
  readonly format: string;
  readonly version: number;
  readonly created: string;
  readonly model: string;
  readonly docs: number;
  readonly vocab: number;
  readonly bits: number;
  readonly groups: Readonly<Record<string, number>>;
  readonly stopwords: readonly string[];
  readonly idf: readonly number[];
  readonly semanticWeight: number;
  readonly groupBonus: number;
  readonly groupCount: number;
  readonly topK: number;
  readonly paraphraseTop1: number;
  readonly abstainThreshold: number;
  readonly teacherDocs?: number;
  readonly baseDocs?: number;
  readonly retrievalEval?: Readonly<Record<string, number>>;
  readonly notes: string;
}

interface RawDoc {
  readonly id: string;
  readonly g: string;
  readonly o: "prompt" | "paraphrase" | "base";
  readonly p: string;
  readonly a: string;
  readonly t: readonly number[];
  readonly s: string;
}

export interface ChatTreeDoc {
  readonly id: string;
  readonly group: string;
  readonly origin: "prompt" | "paraphrase" | "base";
  readonly prompt: string;
  readonly answer: string;
}

export interface ChatTreeBranch {
  readonly doc: ChatTreeDoc;
  readonly score: number;
  readonly lexical: number;
  readonly semantic: number;
  readonly baseScore: number;
  readonly groupBonus: number;
}

export interface ChatTreeResult {
  readonly query: string;
  readonly branches: readonly ChatTreeBranch[];
  readonly predictedGroup: string;
  readonly confidence: number;
  readonly coverage: number;
}

export interface ChatTreeIndex {
  readonly manifest: ChatTreeManifest;
  readonly docs: readonly ChatTreeDoc[];
  readonly search: (query: string, topK?: number) => ChatTreeResult;
}

const BITS = 256;
const WORDS = BITS / 32;

const TOKEN_RE = /[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z0-9]/g;

function tokenizeContent(text: string, stopwords: ReadonlySet<string>): string[] {
  const tokens = text.match(TOKEN_RE) ?? [];
  return tokens
    .map((token) => token.toLowerCase())
    .filter(
      (token) =>
        !stopwords.has(token) && (/[a-z]/.test(token) || /^\d+$/.test(token)),
    );
}

function popcount32(value: number): number {
  let x = value >>> 0;
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  x = (x + (x >>> 4)) & 0x0f0f0f0f;
  return (Math.imul(x, 0x01010101) >>> 24) & 0xff;
}

function hexToWords(hex: string, out: Uint32Array, offset: number): void {
  // The asset stores the signature as one big-endian 256-bit hex integer:
  // word 0 (bits 0..31) is the rightmost 8 hex digits.
  for (let word = 0; word < WORDS; word += 1) {
    const start = hex.length - (word + 1) * 8;
    out[offset + word] = Number.parseInt(hex.slice(start, start + 8), 16);
  }
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export async function loadChatTree(base: string): Promise<ChatTreeIndex> {
  const prefix = base.endsWith("/") ? base : `${base}/`;
  const [manifestResponse, docsResponse, vocabResponse, vectorResponse] =
    await Promise.all([
      fetch(`${prefix}manifest.json`),
      fetch(`${prefix}docs.json`),
      fetch(`${prefix}vocab.txt`),
      fetch(`${prefix}vectors.bin`),
    ]);
  for (const [name, response] of [
    ["manifest.json", manifestResponse],
    ["docs.json", docsResponse],
    ["vocab.txt", vocabResponse],
    ["vectors.bin", vectorResponse],
  ] as const) {
    if (!response.ok) {
      throw new Error(`fetch failed: ${response.status} ${prefix}${name}`);
    }
  }

  const manifest = (await manifestResponse.json()) as ChatTreeManifest;
  const rawDocs = (await docsResponse.json()) as RawDoc[];
  const vocab = (await vocabResponse.text()).split("\n").filter(Boolean);
  const vectorBuffer = await vectorResponse.arrayBuffer();
  const vectors = new Uint32Array(vectorBuffer);
  if (vectors.length !== vocab.length * WORDS) {
    throw new Error("chat tree vector table does not match the vocabulary");
  }
  if (manifest.bits !== BITS) {
    throw new Error(`unsupported Chat Tree bits: ${manifest.bits}`);
  }

  const termIndex = new Map<string, number>();
  vocab.forEach((term, index) => termIndex.set(term, index));
  const stopwords = new Set(manifest.stopwords);
  const idf = Float64Array.from(manifest.idf);

  const docSignatures = new Uint32Array(rawDocs.length * WORDS);
  const docs: ChatTreeDoc[] = rawDocs.map((raw, index) => {
    hexToWords(raw.s, docSignatures, index * WORDS);
    return {
      id: raw.id,
      group: raw.g,
      origin: raw.o,
      prompt: raw.p,
      answer: raw.a,
    };
  });
  const docTerms = rawDocs.map((raw) => raw.t);
  const docGroups = rawDocs.map((raw) => raw.g);
  const order = rawDocs.map((_, index) => index);

  const search = (query: string, topK = manifest.topK): ChatTreeResult => {
    const content = tokenizeContent(query, stopwords);
    const unique = Array.from(new Set(content));
    const queryTerms = unique
      .map((term) => termIndex.get(term))
      .filter((value): value is number => value !== undefined);
    const querySet = new Set(queryTerms);

    let queryIdf = 0;
    for (const term of queryTerms) queryIdf += idf[term] ?? 1;

    const sums = new Int32Array(BITS);
    for (const term of queryTerms) {
      const vector = term * WORDS;
      const weight = idf[term] ?? 1;
      for (let word = 0; word < WORDS; word += 1) {
        const bits = vectors[vector + word]!;
        for (let bit = 0; bit < 32; bit += 1) {
          const index = word * 32 + bit;
          sums[index] =
            (sums[index] ?? 0) +
            (((bits >>> bit) & 1 ? weight : -weight));
        }
      }
    }
    const signature = new Uint32Array(WORDS);
    for (let bit = 0; bit < BITS; bit += 1) {
      if (sums[bit]! >= 0) {
        const word = (bit / 32) | 0;
        signature[word] = (signature[word] ?? 0) | (1 << (bit & 31));
      }
    }
    const hasSignature = queryTerms.length > 0;

    const scored: ChatTreeBranch[] = [];
    for (let index = 0; index < docs.length; index += 1) {
      let shared = 0;
      for (const term of docTerms[index]!) {
        if (querySet.has(term)) shared += idf[term] ?? 1;
      }
      const lexical =
        shared > 0 ? Math.max(1, Math.floor((shared * 1000) / (queryIdf + 1))) : 0;

      let semantic = 0;
      if (hasSignature) {
        let distance = 0;
        const offset = index * WORDS;
        for (let word = 0; word < WORDS; word += 1) {
          distance += popcount32(signature[word]! ^ docSignatures[offset + word]!);
        }
        const raw = Math.floor(((BITS - distance) * 1000) / BITS);
        // Random 256-bit signatures agree about half the time; centre that at
        // zero so an unrelated prompt does not get a free ~500 semantic score.
        semantic = Math.max(0, Math.min(1000, (raw - 500) * 2));
      }
      if (lexical === 0 && semantic === 0) continue;

      const baseScore =
        Math.floor(
          (lexical * (1000 - manifest.semanticWeight) +
            semantic * manifest.semanticWeight) /
            1000,
        );
      scored.push({
        doc: docs[index]!,
        score: baseScore,
        lexical,
        semantic,
        baseScore,
        groupBonus: 0,
      });
    }
    scored.sort((a, b) => b.baseScore - a.baseScore || a.doc.id.localeCompare(b.doc.id));

    const tally = new Map<string, number>();
    for (const branch of scored.slice(0, 24)) {
      tally.set(branch.doc.group, (tally.get(branch.doc.group) ?? 0) + branch.baseScore);
    }
    const rankedGroups = Array.from(tally.entries())
      .sort((a, b) => b[1] - a[1])
      .map(([group]) => group);
    const predictedGroup = rankedGroups[0] ?? "other";
    const bonusGroups = new Set(rankedGroups.slice(0, Math.max(1, manifest.groupCount)));

    if (manifest.groupBonus > 0) {
      for (let index = 0; index < scored.length; index += 1) {
        const branch = scored[index]!;
        if (bonusGroups.has(branch.doc.group)) {
          scored[index] = {
            ...branch,
            score: branch.score + manifest.groupBonus,
            groupBonus: manifest.groupBonus,
          };
        }
      }
      scored.sort((a, b) => b.score - a.score || a.doc.id.localeCompare(b.doc.id));
    }

    const branches = scored.slice(0, Math.max(1, topK));
    const top = branches[0];
    const margin = top ? top.score - (branches[1]?.score ?? 0) : 0;
    const baseConfidence = top
      ? clamp01((top.score - 250) / 600 + Math.min(120, margin) / 2000)
      : 0;
    // A high lexical score with a chance-level semantic signature usually means
    // shared task boilerplate, not the same intent. Keep it plausible, not strong.
    const semanticGate = top
      ? 0.55 + 0.45 * clamp01(top.semantic / 1000)
      : 1;
    const confidence = clamp01(baseConfidence * semanticGate);
    const coverage = content.length > 0 ? queryTerms.length / unique.length : 0;

    return { query, branches, predictedGroup, confidence, coverage };
  };

  return { manifest, docs, search };
}

export function groupCount(manifest: ChatTreeManifest, group: string): number {
  return manifest.groups[group] ?? 0;
}

export function formatScore(value: number): string {
  return String(Math.round(value));
}

export const CHAT_TREE_SUGGESTIONS = [
  "What is a good way to handle a difficult problem?",
  "Do we swallow spiders in our sleep?",
  "Suggest a movie that features a strong female lead character.",
  "Can you provide a code snippet in Java to sort a String array in ascending order?",
] as const;
