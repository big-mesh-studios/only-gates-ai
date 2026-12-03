# Soft Context Trie — results

A route-and-count alternative to the Integer GPT for Luau code generation.
Exact task-level evaluation (generated code is executed against the same
harness as `scripts/eval_luau_tasks.py`), greedy decoding, 200 new tokens.

## Headline

| Model | Artifact | Seen | Question | Unseen | Paraphrase | Para-g | Para-h |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Integer GPT (reported) | 5.2M params | 100% | 75.5% | 63% | 34.5% | — | — |
| **Soft trie, final** | **9.9 MB** | **100%** | **100%** | **100%** | **96.5%** | **96.5%** | **82.0%** |

The GPT row is the run-3 result reported in `docs/MODEL-SIZING.md`, not a
rerun. The trie numbers were produced in this session with a locally built
Luau 0.746 binary.

The final model is a router plus 21 per-intent expert tries, depth 32,
`min_count=2` pruning, integer Q16 Naive Bayes router, value/identifier/string
copy slots, and code-local variable slots. It is 9.9 MB on disk and 338,733
nodes.

## Web demo

A **Soft trie** tab now lives beside the Luau tab in `apps/only-gates-ai`.
`experiments/soft_trie/export_web.py` packs the trained bundle + Q16 router +
tokenizer into a deterministic little-endian `trie.bin`; the browser routes,
backs off, samples, and generates in C/WASM (`src/soft_trie.c`). The packed
artifact is 12.7 MB decimal (12.1 MiB) for 338,733 nodes and 21 experts.

The tab reuses the Luau panel layout and adds an editable prelude and a **Run**
button. The Run path vendors the official Luau 0.747 VM as WASM (694 KB), with
a 2 s deadline, 16 MB memory cap, and no filesystem/network. `print` output is
captured into the Output panel.

Headless-Chromium smoke test against the built app (all passed):

- preset **Print 1 to 20** → generated `for i = 1, 20 ...` → output `1..20`
- paraphrase **from 2 to 6 with a step of 2** → generated the three-slot
  range → output `2 4 6`
- preset **Sum first 50** → generated the accumulator → Run with the 50-value
  prelude → output `1275`

The web model is larger than the 9.9 MB pickle because it stores explicit
per-node parent/count/offset arrays and edge tables; that is the price of a
zero-copy-friendly C layout.

## What it is

```
prompt -> router -> one expert context trie
                     |
                     +-- integer next-token counts
                     +-- backoff via parent (shorter context)
                     +-- value / identifier / string copy slots
                     +-- code-local variable slots
                     |
                     +-> greedy or Q16 look-ahead decode
```

- A node is a token history; its parent is the same history with the oldest
  token dropped, so parent links are the backoff chain.
- `P(next | context) = count / total`; sampling is integer subtraction.
- The router is a multinomial Naive Bayes over prompt words, stored as Q16
  log-probabilities (integers at inference).
- The answer prefix carries `<|intent:...|>` and `<|nslots:...|>` control
  tokens so finite-depth contexts keep the task and slot count visible.
- Value slots are occurrence-based: `from 2 to 6 with a step of 2` keeps three
  distinct slots, so equal values in different roles do not collapse.
- Code-local names become `<var:loop0>`, `<var:local0>`, ... and are filled
  with readable defaults (`i`, `total`, ...) at decode time.

## Ablations

All rows are execution-checked greedy pass@1. "Hand router" is the hand-written
intent rules; "NB router" is the learned integer Naive Bayes router.

| Variant | Seen | Question | Unseen | Paraphrase | Notes |
| --- | --- | --- | --- | --- | --- |
| Single trie + hand router | 92.67% | 93.5% | 92% | 66% | bring-up model, depth 32 |
| Single trie + NB router | 92.67% | 93.5% | 92% | 85% | router helps paraphrase |
| 21 experts + hand router | 100% | 100% | 99% | 63.5% | bad routing poisons experts |
| 21 experts + NB router | 100% | 100% | 100% | 96.5% | final model |
| Final, pruned (9.9 MB) | 100% | 100% | 100% | 96.5% | see pruning note |

The experts are only as good as the router: with the hand rules, per-intent
experts were *worse* on paraphrases than a single trie. Replacing the router
with the learned model is what unlocked the per-intent design.

### Pruning

On the pre-final-router build, the unpruned bundle was 53 MB / 1,702,368 nodes
and the `min_count=2` bundle was 9.9 MB / ~339k nodes. Both scored 100% seen
and 93% paraphrase at that point. The final router adds a few phrase overrides
and lifts both to 96.5%; pruning is orthogonal. Lossy pruning by count is
therefore nearly free on this corpus.

### Look-ahead and attention

On a 50-row slice of `test-paraphrase` with the then-current model:

| Decoder | pass@1 | wall |
| --- | --- | --- |
| greedy | 86% | 0.6 s |
| look-ahead 4 / beam 8 / branch 8 | 86% | 0.7 s |
| context attention | 86% | 0.9 s |

The mechanisms are implemented (`lookahead`, `rank_next`, parent-chain
mixture) and unit-tested (`test_lookahead_prefers_supported_path` demonstrates
a toy case where look-ahead prefers a rarer token with a strong continuation),
but they do not add accuracy when the experts are already confident. Their
expected value is on ambiguous or novel contexts, or with a learned value
function rather than raw counts. This is an honest negative result, not a
missing implementation.

### Teacher distillation

- `Qwen/Qwen2.5-Coder-1.5B-Instruct` on a Colab T4, 336 prompts x 2 samples =
  671 generations in 6.9 minutes.
- Execution filter (`filter_samples.py` against the task harness) kept
  204/671 = 30.4%. The survivors were concentrated in `for_print_range`,
  `function_*`, `if_else*`, `string_*`, and `table_*`; the loop/count/sum
  families mostly failed.
- Rebuilding the pruned bundle with the surviving samples (11 MB) left
  paraphrase at 92% and `-h` at 73.5% on the then-current model — no measurable
  gain. The 1.5B teacher is weak exactly where the trie needed help.
- A 7B teacher, or a better sampling/weighting scheme, is the next experiment.

## Why it generalises

1. **Copy slots** do the heavy lifting for unseen identifiers and values.
   `test-unseen` moves from 63% (GPT) to 100% because `<id:k>` is filled from
   the new prompt instead of being memorised.
2. **Slot canonicalisation** makes `from 1 to 20` and `from 1 to 50` the same
   context. The answer is a template; the value is bound at decode.
3. **Intent routing + experts** removes cross-family template contamination.
   This is what takes `test-question` from 93.5% to 100%.
4. **Occurrence-based numeric slots** preserve repeated values in different
   roles, which fixes the `start == step` case in range loops.
5. **Code-local variable slots** keep `for i ... print(i)` consistent without
   relying on a long context window.

## Remaining failures

`test-paraphrase` is 193/200. The only failures are the two if/else families:

| Family | Pass | Cause |
| --- | --- | --- |
| `if_elseif_grade` | 2/7 | paraphrases reorder `score = 85` and the 90/80 thresholds; value slots are order-based |
| `if_else_health` | 5/7 | same reordering of the assigned value and the threshold |

Everything else is 100% on that split. `test-paraphrase-h` (82%) is the hardest
wording style and is router-limited: the NB router is 82% on that split, and
the remaining errors cluster in `iterate_filter`, `running_min_max`,
`transform_double`, and `while_accumulate`.

The clear next step is **role-aware slots** (`<num:start>`, `<num:finish>`,
`<num:step>`, `<num:threshold>`, `<num:value>`, ...) using the dataset `tags`
for training and a small rule/keyword parser at inference. That should fix the
if/else reordering without touching the rest of the model.

## Integer contract

- Inference uses integer counts, integer sampling, Q16 path scores, and Q16
  log-probabilities for the router. No floating point in the decode path.
- Training, pruning, and report metrics use floats (same pattern as the GPT
  training pipeline). The exported artifact is integers.
- `trie.bin` / `trie-bundle.bin` currently use pickle for the Python
  prototype. The C/WASM export will be a packed binary.

## Compressibility

The trie is a sparse discrete model: 9.9 MB for 339k nodes and 21 experts,
versus 5.2M dense parameters for the GPT. Pruning by `min_count` takes it from
53 MB to 9.9 MB with no measured accuracy loss. The model is also a compressor
in the PPM/CTW sense: its cross-entropy is the code length, so the same counts
that drive prediction can report bits/token. A packed C export with varint
edges and top-k/escape coding should shrink it further.

## Reproduction

Build the final model (router is trained automatically and saved as
`router.bin`):

```sh
python3 experiments/soft_trie/build_trie.py \
  --tasks data/luau-tasks/train.jsonl --max-depth 32 --per-intent --min-count 2 \
  --out experiments/soft_trie/artifacts/trie-bundle.bin \
  --manifest experiments/soft_trie/artifacts/manifest-bundle.json \
  --tokenizer-out experiments/soft_trie/artifacts/tokenizer.json \
  --router-out experiments/soft_trie/artifacts/router.bin
```

Evaluate (the router is loaded automatically from next to the trie):

```sh
python3 experiments/soft_trie/eval_soft_trie.py \
  --trie experiments/soft_trie/artifacts/trie-bundle.bin \
  --tasks data/luau-tasks/test-paraphrase.jsonl --luau-bin /path/to/luau
```

The Luau binary can be built locally with CMake:

```sh
git clone --depth 1 https://github.com/luau-lang/luau.git
cmake -S luau -B luau/build -DCMAKE_BUILD_TYPE=Release -DLUAU_BUILD_TESTS=OFF
cmake --build luau/build --target Luau.Repl.CLI -j4
```

Teacher path (Colab T4):

```sh
colab new -s soft-trie --gpu T4
colab install -s soft-trie transformers accelerate bitsandbytes
colab exec -s soft-trie -f scripts/soft_trie_teacher_colab.py \
  --env MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --env TASKS=/content/luau-teacher.jsonl --env OUT=/content/soft-trie/samples-0.jsonl \
  --env SAMPLES=2 --env BATCH=4 --env MAX_NEW=192 --env MAX_MINUTES=30
colab download /content/soft-trie/samples-0.jsonl \
  experiments/soft_trie/artifacts/samples-0.jsonl -s soft-trie
colab stop -s soft-trie

python3 experiments/soft_trie/filter_samples.py \
  --tasks data/luau-tasks/train.jsonl \
  --samples experiments/soft_trie/artifacts/samples-0.jsonl \
  --out experiments/soft_trie/artifacts/samples-pass.jsonl --luau-bin /path/to/luau
```

## Files

- `soft_trie.py` — trie, backoff, sampling, look-ahead, attention, pruning,
  bundle format.
- `router.py` — integer Q16 Naive Bayes intent router.
- `slots.py` — value/identifier/string extraction, occurrence matching,
  code-local variable slots, slot signatures.
- `build_trie.py` — corpus + teacher samples -> bundle.
- `eval_soft_trie.py` — execution-checked task evaluation.
- `filter_samples.py` — execution filter for teacher samples.
- `test_soft_trie.py` — 21 unit tests.
- `artifacts/` — generated models and eval JSONL (gitignored).

## Caveats

- This is a demo for intuition, not a production model. The pickle artifact and
  the Python decoder are prototype quality.
- The GPT comparison uses reported run-3 numbers, not a same-session rerun.
- The router is a small learned component; its 82% accuracy on `-h` is the
  bottleneck there. Better router features (bigrams, character n-grams) are a
  cheap next experiment.
- Role-aware slots, execution-guided backtracking, and a packed C/WASM export
  are the obvious next steps.
