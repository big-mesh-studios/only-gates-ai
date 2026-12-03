# Soft context trie

A probabilistic, integer-only **next-token predictor** built as a trie of token
histories. It is the research/demo alternative to the integer GPT: same
autoregressive interface, different model class.

The plan and design notes live in [`docs/PLAN-soft-trie.md`](../../docs/PLAN-soft-trie.md).

## Why a context trie, not a corpus prefix trie

A path from the root reads the **most recent token first**. A node at depth `d`
is the context made of the last `d` tokens, and its trie parent drops the oldest
token, so parent links are the backoff chain. Each node stores a separate
`next token -> count` distribution.

```
root
 └─ (newest token) ── ... ── (oldest token)      context path
        next_counts: token -> count              P(next | context)
```

Walking a new history newest-first from the root visits contexts of length
1, 2, ...; the deepest node reached is the longest known suffix. That is the
whole backoff mechanism.

## Integer-only probabilities

- `P(v | context) = C(context -> v) / C(context)` is an exact rational.
- Sampling is integer subtraction: `r = randrange(C)`, walk children.
- Look-ahead path scores are Q16 fractions updated with integer multiply-divide.
- Pruning may use floats at build time; the exported trie is integers only.

## Variable extraction (slot copying)

The build extracts integers, backticked identifiers, and quoted strings from a
prompt and replaces them with atomic slot tokens in both prompt and answer:

```
prompt:        ... runs from 1 to 20 and prints every number.
canonical:     ... runs from <num:0> to <num:1> and prints every number.
canonical code: for i = <num:0>, <num:1> do
                    print(i)
                end
```

A later prompt with `1` to `50` produces the same canonical context and binds
`<num:1>` to `50`. Code literals that do not appear in the prompt (for example
the `1` in `for i = 1, #values`) stay literal. Unbound slots are masked at
decode time, so the model cannot invent a value.

A compact control signature (`<|nslots:2|>`) is placed before `<|assistant|>`.
This lets a finite-context trie see whether a step value was present earlier in
the prompt; without it, depth 14 sometimes emitted a spurious step.

## Results

Final compact model: 9.9 MB, 338,733 nodes, 21 expert tries, integer Q16
router. Execution-checked greedy pass@1:

| Split | GPT (reported) | Soft trie |
| --- | --- | --- |
| test-seen | 100% | 100% |
| test-question | 75.5% | 100% |
| test-unseen | 63% | 100% |
| test-paraphrase | 34.5% | 96.5% |
| test-paraphrase-g | — | 96.5% |
| test-paraphrase-h | — | 82.0% |

See [`REPORT.md`](REPORT.md) for the ablations, teacher experiment, pruning
numbers, and failure analysis.

## Quick start

```sh
# Quick 2k-row demo (single trie, no router training on a subset).
python3 experiments/soft_trie/build_trie.py \
  --tasks data/luau-tasks/train.jsonl --limit 2000 --max-depth 32 \
  --demo --prompt "Write a for loop in Luau that runs from 1 to 50 and prints every number."

# Full final model: router + 21 experts + min_count pruning.
python3 experiments/soft_trie/build_trie.py \
  --tasks data/luau-tasks/train.jsonl --max-depth 32 --per-intent --min-count 2 \
  --out experiments/soft_trie/artifacts/trie-bundle.bin \
  --manifest experiments/soft_trie/artifacts/manifest-bundle.json \
  --tokenizer-out experiments/soft_trie/artifacts/tokenizer.json \
  --router-out experiments/soft_trie/artifacts/router.bin

# Held-out prompts, generation only (no Luau binary required).
python3 experiments/soft_trie/eval_soft_trie.py \
  --trie experiments/soft_trie/artifacts/trie-bundle.bin \
  --tasks data/luau-tasks/test-seen.jsonl --limit 20 --no-exec --show-samples 3

# Execution-checked pass@1 (needs the Luau binary; see below).
python3 experiments/soft_trie/eval_soft_trie.py \
  --trie experiments/soft_trie/artifacts/trie-bundle.bin \
  --tasks data/luau-tasks/test-seen.jsonl --luau-bin /path/to/luau
```

The evaluator loads `router.bin` from next to the trie automatically. Artifacts
are written to `experiments/soft_trie/artifacts/` and gitignored.

## Web demo

The app has a **Soft trie** tab that runs the model in the browser:

```sh
# Pack the pickle bundle + router + tokenizer for the browser.
python3 experiments/soft_trie/export_web.py

# Rebuild the wasm module (the soft-trie C runtime is linked into the same
# core module as the integer GPT) and the app.
pnpm --filter @only-gates-ai/core build
pnpm --filter @only-gates-ai/app build
```

The packed model lives in `apps/only-gates-ai/public/models/soft-trie-luau/`:
`trie.bin` (12.7 MB packed), `tokenizer.json`, and `manifest.json`. The tab
routes and samples in C/WASM (`src/soft_trie.c`), canonicalises slots on the
host, and has a **Run** button that executes the generated snippet in a
vendored Luau 0.747 WASM VM (2 s deadline, 16 MB cap, no filesystem/network).

The Run button prepends an editable prelude extracted from the prompt's
backticked assignments (with sensible defaults for `values`, `scores`,
`items`, ...). Entry: `apps/only-gates-ai/src/components/SoftTriePanel.tsx`.

## Decoding knobs

- `--lookahead L`: expand futures `L` tokens deep and re-rank the next token by
  the best full-path score.
- `--beam B`, `--branch b`: beam width and branching factor.
- `--attention`: mix the whole backoff chain instead of taking the deepest
  context; deeper contexts get more weight.
- `--min-count`, `--max-nodes`, `--gain-delta`: lossy pruning at build time.
  The pruner keeps a node only if its distribution differs from its backoff
  parent, and can enforce a global node budget.
- `--per-intent`: build one expert trie per routed intent. Combine with
  `--min-count 2` for the 9.9 MB final model.
- `--no-router`: use the hand-written intent rules instead of the learned
  integer Naive Bayes router.

## Teacher distillation (Qwen on a Colab T4)

The teacher tokenizer differs from the Luau BPE, so v1 distils by **sampling**
rather than logits. `scripts/soft_trie_teacher_colab.py` enforces a T4.

```sh
colab new -s soft-trie --gpu T4
colab install -s soft-trie transformers accelerate bitsandbytes
colab upload data/luau-tasks/train.jsonl /content/luau-teacher.jsonl -s soft-trie
colab exec -s soft-trie -f scripts/soft_trie_teacher_colab.py \
  --env MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --env TASKS=/content/luau-teacher.jsonl \
  --env OUT=/content/soft-trie/samples-0.jsonl \
  --env SAMPLES=2 --env BATCH=4 --env MAX_NEW=192 --env MAX_MINUTES=30 \
  --timeout 3600
colab download /content/soft-trie/samples-0.jsonl \
  experiments/soft_trie/artifacts/samples-0.jsonl -s soft-trie
colab stop -s soft-trie
```

`colab exec -f` takes the *local* script path; it ships the file to the kernel.
The remote kernel injects its own `-f kernel.json`, which the script ignores.

Then filter by execution and rebuild:

```sh
python3 experiments/soft_trie/filter_samples.py \
  --tasks data/luau-tasks/train.jsonl \
  --samples experiments/soft_trie/artifacts/samples-0.jsonl \
  --out experiments/soft_trie/artifacts/samples-pass.jsonl --luau-bin /path/to/luau
python3 experiments/soft_trie/build_trie.py \
  --tasks data/luau-tasks/train.jsonl --max-depth 32 --per-intent --min-count 2 \
  --samples experiments/soft_trie/artifacts/samples-pass.jsonl \
  --out experiments/soft_trie/artifacts/trie-bundle-teacher.bin \
  --tokenizer-out experiments/soft_trie/artifacts/tokenizer.json \
  --router-out experiments/soft_trie/artifacts/router.bin
```

Start with a stratified subset (300-1,000 prompts); 30k x 8 samples is too
much T4 time. Use `--load-in-4bit` for a 7B teacher.

## Luau execution

The committed task harness needs a real `luau` binary. On Colab, the Luau
notebook downloads `luau-ubuntu.zip`; on Termux use the same flow inside Colab
or point `--luau-bin` at a native build. Without it, use `--no-exec` and inspect
the samples; the evaluator warns and falls back automatically.

## Files

- `slots.py` — value/identifier/string extraction, occurrence matching,
  code-local variable slots, slot signatures.
- `router.py` — integer Q16 Naive Bayes intent router.
- `soft_trie.py` — trie, backoff, sampling, look-ahead, attention, pruning,
  bundle format.
- `build_trie.py` — JSONL + optional teacher samples -> single trie or bundle.
- `eval_soft_trie.py` — execution-checked task evaluation.
- `filter_samples.py` — execution filter for teacher samples.
- `export_web.py` — packed little-endian web model (consumed by `src/soft_trie.c`).
- `test_soft_trie.py` — 21 unit tests.
- `test_web_c.mjs` — C/WASM parity smoke test against the Python sequence.
- `REPORT.md` — results, ablations, failure analysis.
- `artifacts/` — generated (gitignored).

The browser side is in `apps/only-gates-ai`:

- `src/lib/softTrieSlots.ts` — slot extraction/canonicalisation port.
- `src/lib/softTrieWasm.ts` — model fetch + C/WASM route/generate wrapper.
- `src/components/SoftTriePanel.tsx` — the tab UI and Run button.
- `src/lib/luauRuntime/` — vendored Luau VM and `runLuauScript`.

## Current status

Done:

- Full 30k corpus, depth 32, 21 per-intent experts, `min_count=2` pruning:
  9.9 MB / 338,733 nodes.
- Execution-checked results: 100% seen, 100% question, 100% unseen, 96.5%
  paraphrase, 96.5% paraphrase-g, 82% paraphrase-h.
- Ablations: per-intent experts + learned router are the big wins; pruning
  from 53 MB to 9.9 MB is free on these splits; look-ahead/attention are
  accuracy-neutral here.
- Teacher path works end-to-end on a T4; 1.5B Qwen kept 30.4% after execution
  filtering and did not improve the trie.
- Browser demo: **Soft trie** tab, C/WASM trie + router, packed 12.7 MB model,
  and a Run button backed by a vendored Luau 0.747 WASM VM with an editable
  prelude.

Next:

- Role-aware numeric slots (`<num:start>`, `<num:threshold>`, ...) to fix the
  last two if/else paraphrase families, where the paraphrase reorders the
  assigned value and the thresholds.
- Better router features (bigrams/char n-grams) for paraphrase-h.
- 7B teacher or a better sampling/weighting scheme.
- Execution-guided backtracking, learned look-ahead value, and a packed C/WASM
  export.

## Known limits

- Finite context: dependencies longer than `max_depth` are invisible. Code-local
  variable slots mitigate this; role-aware slots are the robust fix.
- A count trie cannot invent syntax; it generalises by backoff, copying, and
  re-ranking.
- Value slots are order/value-based; if a paraphrase reorders a variable
  assignment and the thresholds, the slots can be bound to the wrong role.
- `trie-bundle.bin` currently uses pickle for the Python prototype. The C/WASM
  export will use a packed binary.
