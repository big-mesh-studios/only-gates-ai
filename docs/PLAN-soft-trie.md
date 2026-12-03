# Plan: Soft Context Trie (integer-only alternative demo)

Status: phases 0-4 implemented. The final compact model is 9.9 MB and the
execution-checked results are below. The C/WASM port, role-aware slots, and
learned look-ahead value remain future work.

## Objective

Build a probabilistic, integer-only **context trie** that generates Luau code
from the same task prompts as the existing Integer GPT, as a research/demo
alternative. It should be inspectable, lossy, and capable of:

- exact integer probability arithmetic (fractions stored as integers);
- backoff and look-ahead/backtracking during decoding;
- context attention (a learned mixture over matched contexts);
- variable extraction / slot copying so values in a prompt are reused in code.

This is a joy/demo project for intuition, not a replacement for the shipping
Integer GPT path. Non-goals for v1: browser panel, FPGA lowering, a new
production model bundle.

## Results (2026-12-03)

Execution-checked greedy pass@1 on the repository's Luau task harness:

| Split | Integer GPT (reported) | Soft trie (9.9 MB) |
| --- | --- | --- |
| test-seen | 100% | 100% |
| test-question | 75.5% | 100% |
| test-unseen | 63% | 100% |
| test-paraphrase | 34.5% | 96.5% |
| test-paraphrase-g | — | 96.5% |
| test-paraphrase-h | — | 82.0% |

Final model: 30k rows, depth 32, 21 per-intent expert tries, `min_count=2`
pruning, occurrence-based value slots, code-local variable slots, and an
integer Q16 Naive Bayes intent router. 338,733 nodes / 9.9 MB.

Key findings:

- The learned router is the unlock. With hand rules, per-intent experts were
  *worse* than one trie on paraphrases (63.5% vs 66%); with the NB router they
  reach 96.5%. Add a hand-router single-trie baseline (66%), single trie + NB
  router (85%), and per-intent + NB router (96.5%) to the ablations.
- Copy slots carry unseen identifiers: `test-unseen` 63% -> 100%.
- Intent routing + experts carry canonical questions: 93.5% -> 100%.
- Pruning is nearly free: 53 MB / 1.70M nodes -> 9.9 MB / ~339k nodes, with no
  measured loss on seen/paraphrase.
- Look-ahead and context attention are accuracy-neutral on this corpus
  (86% on a 50-row paraphrase slice for greedy, look-ahead, and attention);
  the mechanisms are implemented and unit-tested.
- A 1.5B Qwen teacher on a Colab T4 produced 671 samples; execution filtering
  kept 30.4%, and rebuilding did not improve the trie. The teacher is weak on
  exactly the loop/count/sum families. A 7B teacher is the next attempt.
- Remaining paraphrase failures are only `if_elseif_grade` and
  `if_else_health`, where the paraphrase reorders the assigned value and the
  thresholds. Role-aware slots are the clear fix.

## The key correction: it is a context trie, not a corpus prefix trie

For next-token prediction the tree must be indexed by **history**. The design is
a trie of reversed contexts:

- root = empty context;
- a path from the root reads **most recent token first**;
- a node at depth `d` is the context consisting of the last `d` tokens;
- the trie **parent** is the context with the oldest token dropped, so parent =
  backoff to a shorter suffix;
- trie **children** add an older token (extend the context backwards);
- each node stores a separate `next -> count` distribution.

Walking a new history newest-first from the root therefore visits contexts of
length `1, 2, ..., k`; the deepest reached node is the longest known suffix of
the history. No Aho-Corasick failure links are needed for backoff.

This is the same object as the context tree in the Sequence Memoizer / PPM
family, expressed as a prefix tree over reversed token histories.

## Integer probability contract

Inference must not use floating point.

- Store integer counts `C(u -> v)` and total `C(u) = sum_v C(u -> v)`.
- `P(v | u) = C(u -> v) / C(u)` is an exact rational.
- **Sampling** is exact integer subtraction:
  `r = randrange(C(u))`, walk children subtracting counts.
- **Path score** is a Q16 fraction (integer numerator over `2^16`):
  `s = (s * C(u -> v) + C(u)/2) / C(u)` in i64.
- An `--exact-rational` mode keeps `(num, den)` reduced by gcd and compares
  paths by cross-multiplication; it is for tests/debugging, not the default.
- The C/WASM port must pass the same "no float in engine" grep guard used by
  `examples/integer-gpt/`.

Training and analysis may use floats (as PyTorch training already does). The
exported trie is integers only.

## Decoding: three directions

- **Down / forward (look-ahead):** expand a beam of candidate continuations up
  to depth `L`, scoring each by the Q16 product of edge fractions. Re-rank the
  immediate next token by the best full-path score, not the local edge count.
  A child that is missing is scored by its backoff node (the longest known
  suffix). This is the main "look-ahead generalises" mechanism: it borrows a
  subtree found under another context and avoids greedy garden paths.
- **Up / backward (backoff):** follow parent links to shorter contexts. This is
  how an unseen long context still gets a distribution.
- **Sideways (backtrack):** keep sibling alternatives in the beam; if a branch
  fails a cheap syntax check (balanced `do`/`end`, closed strings, etc.), pop it
  and try the next-best branch.

Complexity is `O(B * b * L * D)` integer operations per token (`B` beam, `b`
branching, `L` look-ahead depth, `D` max context depth). Memoize
`prepend(node, token)` to avoid re-walking the trie for the same context.

## Attention in the tree

Two distinct meanings; v1 builds the first.

1. **Context attention (modeling).** At a query, the matched contexts form the
   root-to-node chain. Each supplies a next-token distribution. Mix them with
   integer weights `alpha_u`:
   `p(v) = sum_u alpha_u * C_u(v) / C_u`, `sum alpha_u = 2^15`.
   v1 weights: fixed geometric `lambda^depth` (e.g. `lambda = 1/2`), stored as
   Q15 integers. v2: learned per-depth weights from teacher distillation,
   quantized to Q15. v3: small Q8 query/key dot products over node features.
   This is a soft, learned generalization of PPM/CTW backoff, and a single-head
   attention whose "positions" are context lengths.
2. **Tree attention (compute).** When beams share a prefix, evaluate the prefix
   once. Useful for the C/WASM engine later, not needed in Python.

## Variable extraction / slot copying

Goal: "print 1 to 20" then "print 1 to 50" should share one template with a
different value. v1 uses **value-based copy slots**, which is general and does
not need per-family code.

For each training row:

1. `extract_bindings(instruction)` scans the prompt for:
   - integers, deduplicated in order of first appearance;
   - backticked identifiers (`` `values` ``, `` `score` ``);
   - quoted string contents.
2. Canonicalize both the prompt and the code with the same binding map:
   - integer `20` -> `<num:1>`, identifier `values` -> `<id:0>`,
     string content `A` -> `<str:0>`.
   - Only replace whole tokens, longest value first, in a single pass.
3. Tokenize the canonical strings with the Luau BPE plus the slot tokens.
4. Insert canonical prompt + canonical answer into the trie.

Example:

```
prompt:  ... runs from 1 to 20 and prints every number.
code:    for i = 1, 20 do
             print(i)
         end
bindings: num0=1, num1=20
canonical code: for i = <num:0>, <num:1> do print(i) end
```

A later prompt with `1` to `50` produces the same canonical code and binds
`<num:1>` to `50`. A code literal that does not appear in the prompt (for
example the constant `1` in `for i = 1, #values`) stays literal, so fixed
constants are preserved. `test-unseen` should improve for the same reason:
unseen identifiers become `<id:k>` and are copied back at decode time.

At inference:

1. Extract bindings from the user prompt.
2. Canonicalize the prompt and build the context.
3. Decode token ids. Slot tokens are atomic; substitute their bound text only
   when producing the final string. Mask slot tokens whose index is unbound so
   the decoder can never invent a value.
4. Fallback for an unbound slot: learned per-index default (most frequent
   training value) or skip.

Limits / next step: value-based slots can confuse a number that is both a
copied value and a fixed constant. v2 adds **role-aware slots**
(`<num:start>`, `<num:finish>`, `<num:step>`, `<num:threshold>`,
`<num:limit>`, `<num:n>`, `<num:outer>`, `<num:inner>`) using the dataset's
`tags` and prompt regexes. The extractor will be scored against the tags on
the full corpus before it is trusted. `tags` are also used to enrich bindings
during training.

Slot budget: 64 numeric, 32 identifier, 16 string slots. The tokenizer is
extended by appending these to `specialTokens`; `BpeTokenizer.encode()` already
splits on special tokens.

## Lossy pruning

Pruning is a training-time operation; it may use floats internally.

- `max_depth D` (sweep 4/6/8/12).
- `min_count tau` (drop nodes whose total is below tau).
- **Gain test:** keep a node only if its distribution differs from its parent
  (shorter context) by more than `delta`. Integer surrogate:
  `chi2 = sum_v (C_u(v) - expected_v)^2 / expected_v` with
  `expected_v = C_u * P_parent(v)`, or integer milli-nats via a log LUT.
  Keep if `C_u * gain` is large. This is the "does the longer context tell us
  anything new" criterion.
- **Global budget:** rank nodes by `count * gain`, keep the top `B` (e.g. 250k,
  1M, 4M), remove leaves bottom-up.

Report a size vs pass@1 curve, not a single number.

## Training routes

1. **Raw counts (baseline):** insert every position's context up to `D` into
   the trie with count 1. Cheap, gives the n-gram/backoff baseline.
2. **Teacher distillation (recommended for generalization):**
   - Because the teacher (Qwen) and the Luau stack use different tokenizers,
     v1 distills by **sampling**: prompt the teacher with each instruction,
     sample `N` completions, strip fences, tokenize with the canonical Luau BPE,
     and insert the canonicalized sequences as counts.
   - Dense logit distillation is a v2 option only if the trie switches to the
     teacher's tokenizer.
   - Start with a stratified subset (e.g. 1,000-2,000 prompts, N=4-8), not all
     30k x 8, which is too much T4 time. Raw counts can still use all 30k rows.
3. **Learned mixture weights (stretch):** freeze the trie, learn context
   attention weights / look-ahead value in PyTorch, quantize to Q15/Q16.

## Teacher pipeline (Colab, T4)

The user requires a T4 GPU for Qwen. `colab new --gpu T4` is supported by the
installed CLI.

```
colab new -s soft-trie --gpu T4
colab install -s soft-trie transformers accelerate bitsandbytes
colab upload scripts/soft_trie_teacher_colab.py /content/soft_trie_teacher_colab.py -s soft-trie
colab upload data/luau-tasks/train.jsonl /content/luau-train.jsonl -s soft-trie
colab exec -s soft-trie -f /content/soft_trie_teacher_colab.py \
  --env MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --env SAMPLES=4 --env SHARD=0/4 --timeout 5400
colab download /content/soft-trie/samples-0.jsonl experiments/soft_trie/artifacts/ -s soft-trie
colab stop -s soft-trie
```

The script must:

- assert `torch.cuda.is_available()` and `"T4"` in `torch.cuda.get_device_name(0)`
  (with `--allow-other-gpu` only for local debugging), and print the device;
- use `float16` for 1.5B, and `--load-in-4bit` (bitsandbytes) for 7B on a T4;
- use the teacher's chat template, a system prompt asking for Luau code only,
  and strip Markdown fences;
- shard by row index and be resumable (append + flush, skip already-written
  rows), with a `--smoke` mode and a `--limit` budget;
- write `samples-<shard>.jsonl` with `id`, `family`, `instruction`,
  `sample_index`, `text`.

Recommended: `Qwen2.5-Coder-1.5B-Instruct` for the wide sweep,
`Qwen2.5-Coder-7B-Instruct` in 4-bit for one stronger run. Both are Apache 2.0.

## Repo layout

```
docs/PLAN-soft-trie.md                  this file
experiments/soft_trie/
  README.md
  REPORT.md                             results, ablations, failure analysis
  __init__.py
  soft_trie.py                          trie, sampler, backoff, lookahead, attention, prune, bundle
  router.py                             integer Q16 Naive Bayes intent router
  slots.py                              extract/canonicalize/bind, var slots
  build_trie.py                         JSONL + teacher samples -> trie/bundle
  eval_soft_trie.py                     execution-checked task evaluation
  filter_samples.py                     execution filter for teacher samples
  export_web.py                         packed web model + manifest
  test_soft_trie.py                     unittest
  test_web_c.mjs                        C/WASM parity smoke test
  artifacts/                            gitignored trie.bin / samples

src/soft_trie.c / .h                    C/WASM trie + router runtime
apps/only-gates-ai/src/lib/softTrieSlots.ts   host slot canonicalisation
apps/only-gates-ai/src/lib/softTrieWasm.ts    model fetch + C/WASM wrapper
apps/only-gates-ai/src/components/SoftTriePanel.tsx  new tab + Run button
apps/only-gates-ai/src/lib/luauRuntime/       vendored Luau VM (0.747)
scripts/soft_trie_teacher_colab.py      Qwen teacher sampling (T4 guard)
scripts/build_soft_trie_notebook.py     optional notebook builder (later)
```

A C engine (`src/soft_trie.c`, `examples/soft-trie/`) is a later phase, only
if the Python results justify it.

## Phases and acceptance criteria

| Phase | Work | Done when |
| --- | --- | --- |
| 0 | Spike: trie build, suffix/parent backoff, exact sampler on 1k rows | node/edge counts, memory, build time recorded |
| 1 | Raw-count trie, canonical slot tokens, greedy decode | slot 20 -> 50 test passes; sampled frequencies match fractions |
| 2 | Look-ahead beam + parent backoff + context attention | lookahead >= greedy on held-out prompts; attention >= hard backoff |
| 3 | Pruning (gain + budget) | size vs pass@1 curve |
| 4 | Teacher sampling on T4 + distilled trie | distilled > raw counts on paraphrase/unseen |
| 5 | Report | `REPORT.md` with ablations, worked examples, limits |

## Evaluation

- Reuse `scripts/eval_luau_tasks.py` through a thin adapter; execution-checked
  pass@1 on `test-seen`, `test-question`, `test-paraphrase*`, `test-unseen`.
- Slot extractor accuracy against `tags` on the full corpus (per family, per
  field).
- Ablations: raw vs distilled; greedy vs lookahead; hard backoff vs attention;
  depth; pruning budget; slotting on/off; unseen identifiers.
- Report compression (nodes, bytes), decode tokens/sec, and the integer-only
  guarantee once the C engine exists.
- Compare with the current model's reported numbers (seen 100%, question 75.5%,
  unseen 63%, paraphrase 34.5%) to make the trade-off visible, not to claim a
  win.

## Risks

- Trie size: ~3M tokens x depth 8 is tens of millions of insertions; unique
  nodes can be millions. Python dicts are heavy. Measure early; switch the
  builder to arrays/`numpy` or a C helper if needed.
- Q16 score overflow: bound with i64 and document; `__int128` is awkward in
  wasm, so Q16 is the default.
- Attention may not pay for itself; measure before porting.
- Teacher tokenizer mismatch: v1 sampling avoids it; do not quietly mix
  tokenizers.
- Data leakage: split by family and paraphrase style as in
  `data/luau-tasks/README.md`; never insert held-out styles.
- The demo must not overclaim: a count trie generalises by backoff, copying,
  and re-ranking, not by learning new syntax.

## Research anchors

- Infini-gram (COLM 2024): suffix-array n-gram LM with backoff.
  https://arxiv.org/abs/2401.17377
- Sequence Memoizer / hierarchical Pitman-Yor: probabilistic context tree.
  https://www.stats.ox.ac.uk/~teh/research/compling/WooGasArc2011a.pdf
- Context Tree Weighting: Bayesian mixture over context trees.
  https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf
- Transformers can represent n-gram LMs (NAACL 2024).
  https://arxiv.org/abs/2404.14994
- Lookahead decoding (ICML 2024). https://arxiv.org/abs/2402.02057
- Integer-only softmax background: I-BERT https://arxiv.org/abs/2101.01321

## Log

- 2026-12-03: plan written; phase 0/1 implementation started.
- 2026-12-03: phase 0/1 done. Added value slots (num/id/str), slot-count
  signature, intent control token at the start of the answer, and code-local
  variable slots (`<var:loop0>`, `<var:local0>`, ...). Full 30k corpus at depth
  32: 1.74M nodes, 55 MB pickle, ~2.5 min. Held-out prompts generate correct
  code for most families. `test-seen` no-exec run passes qualitatively on
  sum/count/product/transform/search/nested/table/string families. Remaining
  edge cases: `min` sometimes emits the min-max template; `count_and_sum` can
  drop the sum half at shallow depth. `scripts/soft_trie_teacher_colab.py`
  enforces a T4 and is ready for a smoke run.
- Key numeric contract kept: sampling from integer counts; Q16 look-ahead
  scores; pruning may use floats but the exported trie is integers only.
- Design note from bring-up: control tokens must sit at the *start of the
  answer*, not just the end of the prompt, or they scroll out of a finite-depth
  context before the template-selection tokens. Depth 32 is the current
  default; depth 24 is the faster option.
- Variable extraction v1 is occurrence-value-based (`<num:k>`, `<id:k>`,
  `<str:k>`) plus code-local role slots; repeated values in different roles no
  longer collapse. v2 should add role-aware numeric slots
  (`<num:start>`, `<num:finish>`, `<num:step>`, `<num:threshold>`,
  `<num:value>`) scored against the dataset `tags`. That should fix the last
  two if/else paraphrase families.
- Final execution-checked results (greedy, 9.9 MB pruned bundle): seen 100%,
  question 100%, unseen 100%, paraphrase 96.5%, paraphrase-g 96.5%,
  paraphrase-h 82.0%. Router val accuracy 99.4%; per-intent keying and a
  learned router were the decisive changes.
- Teacher: 671 Qwen2.5-Coder-1.5B samples on a T4; execution filter kept 204
  (30.4%); no measurable trie gain. 7B teacher + better weighting is future
  work.
- Look-ahead/attention were accuracy-neutral on a 50-row paraphrase slice
  (86% all three); keep the implementations for ambiguous contexts and future
  learned value functions.
- Final compact artifact: `artifacts/trie-bundle.bin` (9.9 MB, 338,733 nodes,
  21 intents) + `router.bin` + `tokenizer.json`. Demo verified for the 20->50
  value case, the "totals all the values" paraphrase, and the repeated-value
  step case (`from 2 to 6 with a step of 2`).
- Web demo added: a **Soft trie** tab in `apps/only-gates-ai`. The packed
  browser model (`apps/only-gates-ai/public/models/soft-trie-luau/`, 12.7 MB)
  is produced by `experiments/soft_trie/export_web.py`; routing and generation
  run in C/WASM (`src/soft_trie.c`, exported from the core module). The tab
  reuses the Luau panel UI and adds an editable prelude plus a **Run** button
  backed by a vendored Luau 0.747 WASM VM (2 s / 16 MB cap).
- C/WASM parity smoke test: `experiments/soft_trie/test_web_c.mjs` reproduces
  the Python greedy sequence exactly from the packed model.
- The C runtime is linked into the existing `only-gates-ai` wasm module rather
  than a second module; `wasm-types.ts` exposes `_soft_trie_*` and `HEAPU16`.
- Headless-Chromium end-to-end check of the built app passed: tab loads the
  packed model, "Print 1 to 20" generates and Runs to `1..20`, the paraphrase
  "from 2 to 6 with a step of 2" generates and Runs to `2 4 6`, and "Sum first
  50" Runs with the 50-value prelude to `1275`.
