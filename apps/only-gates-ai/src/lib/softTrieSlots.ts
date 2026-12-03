/**
 * Host-side slot extraction for the soft context trie.
 *
 * This is a TypeScript port of the parts of `experiments/soft_trie/slots.py`
 * that the browser needs: extract copy values from a prompt, canonicalise the
 * prompt to `<num:k>`/`<id:k>`/`<str:k>`, and turn generated tokens back into
 * text with the prompt values and readable variable defaults.
 *
 * The trie and router themselves run in C/WASM; this file is only string
 * handling.
 */

export interface SoftTrieBindings {
  readonly numbers: readonly string[];
  readonly identifiers: readonly string[];
  readonly strings: readonly string[];
}

interface ScannedWord {
  readonly start: number;
  readonly end: number;
  readonly text: string;
  readonly isNumber: boolean;
}

const MAX_NUM_SLOTS = 64;
const MAX_ID_SLOTS = 32;
const MAX_STR_SLOTS = 16;

const BACKTICK_RE = /`([^`\n]+)`/g;
const QUOTED_RE = /"([^"\n]*)"|'([^'\n]*)'/g;
const SLOT_RE = /^<(num|id|str):(\d+)>$/;
const VAR_SLOT_RE = /^<var:(loop[0-3]|key|value|func|param[0-3]|local[0-7])>$/;
const SLOT_SPLIT_RE =
  /(<(?:num|id|str):\d+>|<var:(?:loop[0-3]|key|value|func|param[0-3]|local[0-7])>)/;

const KEYWORDS = new Set([
  "and", "break", "continue", "do", "else", "elseif", "end", "export",
  "false", "for", "function", "if", "in", "local", "nil", "not", "or",
  "repeat", "return", "then", "true", "type", "until", "while",
  "print", "pairs", "ipairs", "table", "string", "math", "tostring",
  "tonumber", "typeof", "require", "task", "wait", "spawn", "game",
  "workspace", "script", "self", "assert", "error", "pcall", "xpcall",
  "select", "next", "rawget", "rawset", "setmetatable", "getmetatable",
]);

const isWordChar = (char: string): boolean => /[A-Za-z0-9_]/.test(char);
const isDigit = (char: string): boolean => char >= "0" && char <= "9";
const isIdentStart = (char: string): boolean =>
  (char >= "A" && char <= "Z") ||
  (char >= "a" && char <= "z") ||
  char === "_";

/**
 * Scans the same tokens as the Python `_WORD_RE`: numbers are not matched
 * inside identifiers or floats, and identifiers may follow a dot
 * (`record.title` is a copy position).
 */
export function scanWords(text: string): ScannedWord[] {
  const out: ScannedWord[] = [];
  const length = text.length;
  let index = 0;
  while (index < length) {
    const char = text[index] ?? "";
    const previous = index > 0 ? text[index - 1] ?? "" : "";

    if (
      (char === "-" && isDigit(text[index + 1] ?? "")) ||
      isDigit(char)
    ) {
      if (isWordChar(previous) || previous === ".") {
        index += 1;
        continue;
      }
      let cursor = index + (char === "-" ? 1 : 0);
      while (cursor < length && isDigit(text[cursor] ?? "")) cursor += 1;
      const next = text[cursor] ?? "";
      const nextNext = text[cursor + 1] ?? "";
      if (!isWordChar(next) && !(next === "." && isDigit(nextNext))) {
        out.push({
          start: index,
          end: cursor,
          text: text.slice(index, cursor),
          isNumber: true,
        });
        index = cursor;
        continue;
      }
      index += 1;
      continue;
    }

    if (isIdentStart(char)) {
      if (isWordChar(previous)) {
        index += 1;
        continue;
      }
      let cursor = index + 1;
      while (cursor < length && isWordChar(text[cursor] ?? "")) cursor += 1;
      out.push({
        start: index,
        end: cursor,
        text: text.slice(index, cursor),
        isNumber: false,
      });
      index = cursor;
      continue;
    }

    index += 1;
  }
  return out;
}

const dedupe = (values: readonly string[]): string[] => {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const value of values) {
    if (!value || seen.has(value)) continue;
    seen.add(value);
    out.push(value);
  }
  return out;
};

const maskTableLiterals = (text: string): string =>
  text.replace(BACKTICK_RE, (match, content: string) =>
    content.includes("{") && content.includes("}")
      ? " ".repeat(match.length)
      : match,
  );

const maskQuotedStrings = (text: string): string =>
  text.replace(QUOTED_RE, (match) => " ".repeat(match.length));

export function extractBindings(text: string): SoftTrieBindings {
  const prose = maskQuotedStrings(maskTableLiterals(text));
  const numbers = scanWords(prose)
    .filter((word) => word.isNumber)
    .map((word) => word.text)
    .slice(0, MAX_NUM_SLOTS);

  const identifiers: string[] = [];
  for (const match of text.matchAll(BACKTICK_RE)) {
    const content = (match[1] ?? "").replace(QUOTED_RE, " ");
    for (const word of scanWords(content)) {
      if (!word.isNumber && !KEYWORDS.has(word.text)) {
        identifiers.push(word.text);
      }
    }
  }

  const strings: string[] = [];
  for (const match of text.matchAll(QUOTED_RE)) {
    const content = match[1] ?? match[2] ?? "";
    if (content && content.trim() && content.length <= 64) {
      strings.push(content);
    }
  }

  return {
    numbers,
    identifiers: dedupe(identifiers).slice(0, MAX_ID_SLOTS),
    strings: dedupe(strings).slice(0, MAX_STR_SLOTS),
  };
}

export function slotValues(bindings: SoftTrieBindings): Map<string, string> {
  const values = new Map<string, string>();
  bindings.numbers.forEach((value, index) => values.set(`<num:${index}>`, value));
  bindings.identifiers.forEach((value, index) => values.set(`<id:${index}>`, value));
  bindings.strings.forEach((value, index) => values.set(`<str:${index}>`, value));
  return values;
}

const replaceQuotedStrings = (
  text: string,
  bindings: SoftTrieBindings,
): string => {
  if (bindings.strings.length === 0) return text;
  const values = new Map<string, string>();
  bindings.strings.forEach((value, index) => values.set(value, `<str:${index}>`));
  return text.replace(
    /"([^"\n]*)"|'([^'\n]*)'/g,
    (match, double: string | undefined, single: string | undefined) => {
      const content = double ?? single ?? "";
      const slot = values.get(content);
      if (slot === undefined) return match;
      const quote = match[0] ?? '"';
      return `${quote}${slot}${quote}`;
    },
  );
};

const replacePromptPart = (
  part: string,
  bindings: SoftTrieBindings,
  counter: number,
): { text: string; counter: number } => {
  const idMap = new Map<string, string>();
  bindings.identifiers.forEach((value, index) =>
    idMap.set(value, `<id:${index}>`),
  );
  const skip: Array<[number, number]> = [];
  for (const match of part.matchAll(BACKTICK_RE)) {
    const content = match[1] ?? "";
    if (content.includes("{") && content.includes("}")) {
      const start = match.index ?? 0;
      skip.push([start, start + match[0].length]);
    }
  }

  const out: string[] = [];
  let last = 0;
  for (const word of scanWords(part)) {
    out.push(part.slice(last, word.start));
    const identifier = idMap.get(word.text);
    if (identifier !== undefined) {
      out.push(identifier);
    } else if (word.isNumber) {
      const inData = skip.some(
        ([start, end]) => word.start >= start && word.start < end,
      );
      if (!inData && counter < bindings.numbers.length) {
        out.push(`<num:${counter}>`);
        counter += 1;
      } else {
        out.push(word.text);
      }
    } else {
      out.push(word.text);
    }
    last = word.end;
  }
  out.push(part.slice(last));
  return { text: out.join(""), counter };
};

export function canonicalizePrompt(
  text: string,
  bindings: SoftTrieBindings,
): string {
  if (
    bindings.numbers.length === 0 &&
    bindings.identifiers.length === 0 &&
    bindings.strings.length === 0
  ) {
    return text;
  }
  const withStrings = replaceQuotedStrings(text, bindings);
  const parts = withStrings.split(SLOT_SPLIT_RE);
  const out: string[] = [];
  let counter = 0;
  for (const part of parts) {
    if (!part) continue;
    if (SLOT_RE.test(part) || VAR_SLOT_RE.test(part)) {
      out.push(part);
    } else {
      const replaced = replacePromptPart(part, bindings, counter);
      counter = replaced.counter;
      out.push(replaced.text);
    }
  }
  return out.join("");
}

export function countSignature(bindings: SoftTrieBindings): string {
  return (
    `<|nslots:${bindings.numbers.length}|>` +
    `<|islots:${bindings.identifiers.length}|>` +
    `<|sslots:${bindings.strings.length}|>`
  );
}

export interface SlotTokenizer {
  readonly vocab: readonly string[];
  idFor(token: string): number | undefined;
  tokenFor(id: number): string | undefined;
  decode(ids: readonly number[]): string;
}

export function unboundSlotIds(
  tokenizer: SlotTokenizer,
  bindings: SoftTrieBindings,
): number[] {
  const bound = new Set(slotValues(bindings).keys());
  const out: number[] = [];
  const push = (token: string): void => {
    if (bound.has(token)) return;
    const id = tokenizer.idFor(token);
    if (id !== undefined) out.push(id);
  };
  for (let index = 0; index < MAX_NUM_SLOTS; index++) push(`<num:${index}>`);
  for (let index = 0; index < MAX_ID_SLOTS; index++) push(`<id:${index}>`);
  for (let index = 0; index < MAX_STR_SLOTS; index++) push(`<str:${index}>`);
  return out;
}

export function controlIdsToBan(tokenizer: SlotTokenizer): number[] {
  const out: number[] = [];
  tokenizer.vocab.forEach((token, id) => {
    if (token === "<|end|>") return;
    if (token.startsWith("<|") && token.endsWith("|>")) out.push(id);
  });
  return out;
}

export function decodeSoftTrieTokens(
  tokenizer: SlotTokenizer,
  ids: readonly number[],
  bindings: SoftTrieBindings,
  varDefaults: Readonly<Record<string, string>>,
): string {
  const values = slotValues(bindings);
  const out: string[] = [];
  const pending: number[] = [];
  const flush = (): void => {
    if (pending.length === 0) return;
    out.push(tokenizer.decode(pending));
    pending.length = 0;
  };

  for (const id of ids) {
    const token = tokenizer.tokenFor(id);
    if (token === undefined) continue;
    if (SLOT_RE.test(token)) {
      flush();
      out.push(values.get(token) ?? "");
    } else if (VAR_SLOT_RE.test(token)) {
      flush();
      out.push(varDefaults[token] ?? "v");
    } else if (token.startsWith("<|") && token.endsWith("|>")) {
      // Control token, not part of the answer text.
      continue;
    } else {
      pending.push(id);
    }
  }
  flush();
  return out.join("");
}

const escapeRegExp = (value: string): string =>
  value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Apply the router's synonym folding before handing text to the C router. */
export function normalizeRouterText(
  text: string,
  synonyms: Readonly<Record<string, string>>,
): string {
  const keys = Object.keys(synonyms);
  if (keys.length === 0) return text.toLowerCase();
  keys.sort((a, b) => b.length - a.length);
  const pattern = new RegExp(`\\b(${keys.map(escapeRegExp).join("|")})\\b`, "g");
  return text.toLowerCase().replace(pattern, (word) => synonyms[word] ?? word);
}

const DEFAULT_PRELUDE: ReadonlyArray<readonly [string, string]> = [
  [
    "values",
    "{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, " +
      "20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, " +
      "37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50 }",
  ],
  ["scores", "{ 42, 81, 95, 60, 77 }"],
  ["items", '{ "sword", "shield", "potion" }'],
  ["numbers", "{ 1, 2, 3, 4, 5 }"],
  ["data", "{ 3, 8, 1, 9 }"],
];

/**
 * Builds an editable prelude from `name = value` snippets in the prompt,
 * filling in common array names so the generated snippet has something to run.
 */
export function defaultPreludeFor(instruction: string): string {
  const assignments = new Map<string, string>();
  for (const match of instruction.matchAll(BACKTICK_RE)) {
    const content = match[1] ?? "";
    const assignment = /^\s*([A-Za-z_]\w*)\s*=\s*(.+)$/s.exec(content);
    if (!assignment) continue;
    const name = assignment[1] ?? "";
    const value = (assignment[2] ?? "").trim();
    if (!name || !value) continue;
    if (
      value.startsWith("{") ||
      /^-?\d+$/.test(value) ||
      /^["']/.test(value)
    ) {
      assignments.set(name, value);
    }
  }
  for (const [name, value] of DEFAULT_PRELUDE) {
    if (!assignments.has(name)) assignments.set(name, value);
  }
  return (
    "-- Editable prelude: values the generated snippet may use.\n" +
    Array.from(assignments, ([name, value]) => `local ${name} = ${value}`).join("\n")
  );
}
