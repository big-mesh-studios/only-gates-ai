# Soft Chat Trie — Phase 0/1 + Chat Tree demo

An experiment toward a **matmul-free, integer-only conversational model** for a
single phone CPU: a Qwen-distilled / OpenHermes-trained context model with
prompt retrieval, topic routing, backoff, and copy slots.

Phase 0 compares the two storage structures on the same 2.67M-token OpenHermes
sample:

- an explicit depth-6 context trie, using the tested `src/soft_trie.c` engine;
- a suffix-array ∞-gram, built with `libsais`.

The headline result and failure analysis are in [`REPORT.md`](REPORT.md).

## TL;DR

| | Suffix array | Trie d6 |
|---|---:|---:|
| Uncompressed | 14.7 MB | 280 MB |
| zstd -19 | 9.5 MB | 59 MB |
| Native greedy | 39.7k tok/s | 828k tok/s |
| Context | arbitrary | depth 6 |

- The trie is ~21× faster but ~19× larger. The SA is the structure that scales
  to a 100 MB–1 GB corpus.
- Neither structure chats usefully on 2.67M tokens. SA backoff matches ~2
  tokens of a held-out prompt and produces word salad; the d6 trie falls back
  to canned frequent contexts.
- Retrieval-only is coherent but often answers the wrong question. Word2Bits
  semantic retrieval improves topic, not intent.
- The binding constraint is **retrieval precision + corpus size**, not integer
  decoding speed.

## Files

- `fetch_openhermes.py` — spread sample via the HF datasets-server rows API.
- `tokenize_sample.py` — 32k word/punctuation vocabulary, train stream, pairs.
- `build_pair_corpus.py` — `<|user|>prompt<|assistant|>response` pair stream.
- `make_eval_prompts.py` — binary prompts for the native CLIs.
- `build_sa.c` — `libsais` suffix-array builder.
- `build_chat_trie.cpp` — packed d6 trie builder (soft-trie layout).
- `chat_cli.c` — native trie benchmark/generator.
- `chat_sa_cli.c` — native suffix-array benchmark/generator.
- `source_router.py` — integer-friendly source/topic NB router.
- `retrieval.py` — source-gated IDF + Word2Bits reranker and evaluation.
- `sample_openhermes_json.py` — streaming reservoir sample from the 1.9 GB
  OpenHermes JSON array (used for the 80k/25M-token spike).
- `word2bits.py` — compact 50k/400k Word2Bits asset builder (256-bit signs).
- `select_teacher_prompts.py` — stratified 1,200-prompt teacher set.
- `merge_teacher_pairs.py` — merge answers/paraphrases into a retrieval corpus.
- `compare_retrieval.py` — same-prompt before/after artifact comparison.
- `make_generalization_splits.py` — frozen unseen-prompt / paraphrase / OOD splits.
- `retrieval_v2.py` — fields, stemming, Dice lexical, pooled or MaxSim semantic,
  and abstention sweeps.
- `merge_teacher_jsonl.py` — merge checkpointed teacher shards by prompt id.
- `build_chat_tree_demo.py` — builds the browser Chat Tree asset (teacher-only
  or hybrid with OpenHermes base pairs).
- `run_phase1.sh` — tokenize → pair corpus → SA → eval prompts → retrieval.
- `spike_sa.py` — Python SA + IDF + Word2Bits + retrieval mixture reference.
- `scripts/chat_trie_teacher_colab.py` — Qwen-7B teacher runner (vLLM / bnb).
- `REPORT.md` — results, examples, go/no-go, next spike.

## Phase 1 result (25M tokens)

80k conversations, 27.5M train tokens, 80,011 pairs, 500 eval. SA 152 MB
uncompressed / **105 MB zstd** / **32.4k tok/s** on the phone. Router eval
group accuracy 66.5%; mean token F1 0.166 (router) vs 0.171 (no router).
Scaling 10× improved F1 from 0.142 to ~0.17. Still a retrieval demo, not chat.

## Semantic retrieval result

The bundled 4k/64 Word2Bits vectors covered 34.1% of the 80k eval content
words. Compact 50k/256 and 400k/256 assets cover 71.5% and 86.2%. On the same
first 100 prompts, F1 went 0.139 → 0.157 → 0.166; the source router adds
topical match (76% top-1 true group) but not answer overlap (0.167). The 400k
asset is 17.2 MB; the 50k asset is 2.1 MB. See `REPORT.md`.

## Qwen teacher + Chat Tree

`Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` answered 1,200 stratified prompts and
wrote 1,173 self-contained paraphrases on a Colab T4 in ~21 minutes (~107
tok/s). On its own corpus, held-out paraphrases retrieve the original prompt
**90.3%** of the time (code/math 97.5%, factual 93.6%, other 91.7%, general
83.6%, writing 76.6%). Merged into the 80k index it is only 1.4% of documents,
so the 80k F1 stays ~0.17.

The shipped **Chat Tree** tab is a hybrid index: 10k OpenHermes pairs + 1,200
teacher prompts and their paraphrases, **11,701 documents**, a 25,107-word
256-bit Word2Bits vocabulary, lexical + XOR/popcount scoring, and **17.3 MB**
of static assets. It is retrieval, not generation. A 0.45 confidence threshold
makes it abstain instead of guessing; on the held-out teacher split, the
high-confidence subset reaches ~0.45 token F1 at ~8% coverage.

The teacher-only index (2,373 docs, 2.3 MB) is still the cleanest evaluation
of the distillation step: 90.3% paraphrase hit@1.

```sh
# Teacher prompts -> T4 (see the script docstring for the Colab CLI flow).
python3 experiments/chat_trie/select_teacher_prompts.py --rows 1200

# Frozen unseen / paraphrase / OOD splits.
python3 experiments/chat_trie/make_generalization_splits.py

# After downloading teacher-pairs-*.jsonl, build the hybrid demo asset.
python3 experiments/chat_trie/build_chat_tree_demo.py \
  --base-pairs experiments/chat_trie/data/bench/base10k/pairs.jsonl \
  --base-limit 10000
# writes apps/only-gates-ai/public/models/chat-tree/
```

## Quick start

See the "Reproduce" section in `REPORT.md`. The steps are:

```sh
python3 experiments/chat_trie/fetch_openhermes.py --rows 8000
python3 experiments/chat_trie/tokenize_sample.py
python3 experiments/chat_trie/build_pair_corpus.py
python3 experiments/chat_trie/make_eval_prompts.py
# build libsais, then the SA, trie, and native CLIs
```

The experiment uses a word-level tokenizer for speed. The final chat model
should use the 32k byte-level BPE trained in a later phase.

## Generalization work

`GENERALIZATION_PLAN.md` tracks the next phase: frozen unseen-prompt splits,
answer-side fields, stemming, token-level binary MaxSim, a larger checkpointed
teacher set, and a learned integer reranker with abstention.

First result: paraphrase retrieval is saturated (~91%), but held-out prompts
retrieve poorly (unseen F1 ~0.08–0.09, group ~50%). Answer fields and stemming
help precision, not unseen recall; data coverage and token-level matching are
the next levers. The 5k teacher prompt pool is ready, with zero overlap against
the held-out prompts.

## Next steps

- Scale the teacher set to 10k+ prompts if the 80k index is the target; 1.2k is
  a demo corpus, not a retrieval fix.
- Copy slots, a confidence threshold, and multiturn context in the Chat Tree.
- A learned reranker over the integer lexical + semantic features.
- Explicit trie only as a short-context hot cache.

## Attribution

Word2Bits subset: Apache-2.0, see `third-party/word2bits/README.md`.
OpenHermes 2.5 is a compilation with mixed upstream licenses; do not
redistribute raw conversations. Luau/suffix-array code is this repository's.
