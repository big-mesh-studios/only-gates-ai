# Chat Tree Generalization Plan

Status: **Stage 0 complete; Stage 1/2 first pass complete; hybrid demo shipped.**
Paraphrase retrieval is saturated (~91%), while held-out prompts were the real
problem. Scaling the index from 960 prompts to 10k base + 960 teacher prompts
raises high-confidence unseen F1 from ~0.21 to ~0.45, and the Chat Tree tab now
ships that 11,701-doc / 17.3 MB hybrid index with a 0.45 abstention threshold.

T4 capacity is currently unavailable (`Service Unavailable`); L4/G4/A100 are
not entitled on this account. The 3B teacher benchmark and 5k data factory are
ready to run when a T4 is assigned.

This file is the durable record of the generalization work. The current
results and failure analysis remain in `REPORT.md`; the earlier phase plan is
`PLAN.md`.

## Goal

Make the **Chat Tree retrieval** generalize beyond near-verbatim prompts while
staying matmul-free and integer-only at inference.

The count/trie/suffix-array model is not expected to reason. Generalization
must come from:

1. a better document representation (answer fields, token-level semantics),
2. more teacher paraphrases / generated queries,
3. a small offline-trained integer reranker,
4. calibrated abstention when confidence is low.

## Current baseline (2026-12-04)

| Metric | Value |
|---|---:|
| Teacher prompts | 1,200 |
| Teacher paraphrases | 1,173 |
| Paraphrase → original prompt, top-1 | 90.3% |
| 80k corpus mean token F1 (400k/256, router) | 0.167 |
| Chat Tree asset | 2.3 MB, 2,373 docs, 9,315-word/256-bit vocab |

Known failure modes:

- Pooled 256-bit majority signature washes out rare intent words
  (`reverse a list` → `sort a list of tuples`).
- Query-normalized lexical score lets one shared entity dominate
  (`capital of Australia` → Tasmanian Parliament answer).
- Only prompts/paraphrases are indexed; answer text is not.
- 1,200 prompts cannot cover arbitrary topics (CSS, common facts, etc.).

## Decisions

- Target system: **Chat Tree retrieval**, not the Luau soft-trie generator.
- Teacher compute: ramp with checkpoints; 5k prompts first, then 10k if the
  scaling curve is still improving. Do not pre-commit to 25k.
- Offline-trained integer reranker is allowed. Inference must not use large
  matmuls; a ~20-feature integer dot product or tree is acceptable.
- Low-confidence queries **abstain**; nearest branches may be shown collapsed
  and greyed as low-confidence.
- Keep the 400k/256 Word2Bits asset and the existing teacher questions.
- Hold out by **prompt**, not by paraphrase, for reranker training/evaluation.

## Stage 0 — Benchmarks (current)

Create frozen splits under `experiments/chat_trie/data/bench/`:

- `teacher-unseen-index.jsonl` — 80% of teacher rows (960 prompts) plus their
  paraphrases, for indexing.
- `teacher-unseen-eval.jsonl` — 20% held-out prompts (240) with reference
  teacher answer. Query with the original held-out prompt.
- `teacher-paraphrase-eval.jsonl` — 1,173 paraphrases, reference prompt id and
  answer. Index only the original 1,200 prompts.
- `ood-eval.jsonl` — the 500 OpenHermes held-out conversations.
- `manifest.json` — seed, counts, split definition.

Metrics:

- unseen-prompt: top-1 answer correctness (Qwen judge on 200), answer-type /
  entity match, top-1 group, MRR@5.
- paraphrase: top-1 id match, MRR@5.
- OOD: top-1 group, MRR@5, token F1 (200 max for speed).
- abstention: risk-coverage curve; answered precision and coverage.

Judge runs later on the T4 with Qwen2.5-7B. Until then use token F1 +
Word2Bits semantic similarity + top-1 group as local proxies.

### Stage 0/1 results (first pass)

Frozen splits: 960 unseen-index prompts (1,897 docs incl. paraphrases), 240
held-out prompts, 1,173 paraphrase queries, 500 OOD conversations.

| Config | Paraphrase top-1 | Unseen group | Unseen F1 | Unseen answer-sem |
|---|---:|---:|---:|---:|
| prompt, qnorm, no stem | 91.2% | 49.2% | 0.076 | 680 |
| + answer field | 92.4% | 48.8% | 0.080 | 687 |
| + stem | 90.5% | 48.8% | 0.075 | 675 |
| prompt+answer, Dice, stem | 91.3% | 51.7% | 0.088 | 688 |

At confidence ≥0.5 the unseen answered set is tiny (3–5% coverage), which is
why abstention matters. The paraphrase score is not a generalization metric.
Answer fields and stemming help paraphrase precision, but not unseen recall;
the index needs token-level semantics and much more data.

## Teacher model choice

Candidates checked on Hugging Face:

| Model | Quant | Notes |
|---|---|---|
| Qwen2.5-7B-Instruct | GPTQ-Int4 | current teacher; ~107 tok/s |
| Qwen2.5-3B-Instruct | GPTQ-Int4 | ~2–3× faster expected; no thinking mode |
| Qwen2.5-1.5B-Instruct | GPTQ-Int4 | fastest; lower paraphrase fidelity |
| Qwen3-4B-Instruct-2507 | BF16 | newer non-thinking model; needs on-the-fly quant |
| Qwen3-4B | AWQ | T4-friendly; thinking mode must be disabled |

Plan: run a 20-prompt smoke with Qwen2.5-3B GPTQ and compare throughput and
answer/paraphrase quality against the 7B baseline. If the 3B is acceptable, use
it for bulk paraphrase generation and reserve the 7B for a quality-check
subset or final answers.

## Stage 1 — Fields, stemming, symmetric lexical score

- Document fields: `prompt`, `paraphrase`, `answer`.
  - lexical weights: prompt 1.0, paraphrase 1.0, answer 0.4.
  - answer terms help factual questions (question shares “Canberra” with the
    answer even if the prompt does not).
- Stemming: Snowball/Porter for query and index terms.
- Character 3–5-gram hash for OOV/typos, low weight.
- Symmetric lexical score (Dice/BM25-style), so long boilerplate docs cannot
  win on one shared entity.
- Optional PMI query expansion: top-8 corpus co-occurrence neighbours at
  weight 0.3; test only if fields + stemming plateau.

Gate: ≥5 points improvement on unseen/paraphrase over the frozen baseline.

### Data-scale result (100 unseen prompts, same split)

The 240 held-out prompt texts were removed from every base index. F1 is token
overlap against the held-out teacher answer; treat it as a relative signal, not
a correctness score.

| Index | Overall F1 | F1 @ conf≥0.4 | Coverage @0.4 | F1 @ conf≥0.5 | Coverage @0.5 |
|---|---:|---:|---:|---:|---:|
| 960 teacher prompts | 0.088 | 0.212 | 4.6% | 0.232 | 3.3% |
| 10k OpenHermes base | 0.084 | 0.358 | 10.0% | 0.428 | 8.0% |
| 10k base + 960 teacher | **0.091** | **0.377** | 10.0% | **0.452** | 8.0% |
| 80k OpenHermes base | **0.117** | 0.255 | **30.0%** | 0.314 | **18.0%** |

Interpretation: 10k is the precision sweet spot; 80k buys coverage but adds
long/noisy answers. The hybrid keeps the teacher answers and adds base
coverage. High-confidence group match on the hybrid is 80–87%.

### Hybrid demo asset

`build_chat_tree_demo.py --base-pairs data/bench/base10k/pairs.jsonl` produces:

| Field | Value |
|---|---:|
| Documents | 11,701 |
| Teacher docs | 2,373 |
| OpenHermes base docs | 9,328 |
| Vocabulary | 25,107 words × 256 bits |
| Asset size | 17.3 MB |
| Abstain threshold | 0.45 |

Browser checks:

- exact teacher prompt → 100%, correct answer;
- “How do I reverse a list in Python?” → 83%, correct base answer;
- “How do I center a div in CSS?” → 42%, **abstains**, 5 greyed branches;
- “What is the capital of Australia?” → 43%, **abstains**.

### Stage 2 first result

Token-level MaxSim is implemented in `retrieval_v2.py` (`--semantic-mode
maxsim`). On the unseen split it improves F1 only from 0.088 to 0.093, and
group match stays ~49%. At confidence ≥0.5 coverage is 4.2% with F1 0.233.
The representation helps precision at the tail, but the 960-prompt index still
does not contain the answer. **Data coverage is the binding constraint.**

## Stage 2 — Token-level binary MaxSim

Replace one pooled 256-bit signature per document with one 256-bit vector per
content term. Score each query term against its best document term:

```
token_score = Σ_q idf(q) · max_d (256 − Hamming(q, d))
```

Still XOR + popcount, integer-only.

Storage estimate: ~12 terms/doc × 32 B ≈ 0.4 KB/doc.
- 2.4k docs: ~1 MB.
- 20k docs: ~8 MB.
- 80k docs: ~31 MB, plus term ids. Keep C/WASM or candidate pruning for 80k.

Gate: ≥10 points over the pooled signature on unseen/paraphrase.

## Stage 3 — Checkpointed teacher expansion

Extend `scripts/chat_trie_teacher_colab.py`:

- `--paraphrases N` (3–5).
- optional answer-derived query (Doc2Query direction).
- `SHARD=i/n`, append-only output, resume by prompt id.
- `MAX_MINUTES=75` per Colab run; download each shard; restart the kernel
  between runs to release the ~5 GB vLLM allocation.
- `data-manifest.json` tracks completed prompt ids.

Ramp:

| Prompts | Paraphrases | Teacher tokens | T4 time |
|---:|---:|---:|---:|
| 5,000 | 3 | ~1.0M | ~3–3.5 h |
| 10,000 | 3 | ~2.0M | ~6–7 h |
| 25,000 | 3 | ~5.0M | ~15–18 h |

Evaluate at 2.5k and 5k; extend only if unseen-prompt correctness improves.

Selection: stratified from the 80k pairs, excluding the 500 eval conversations
and the existing 1,200 prompts. 5k quotas: factual 1,500, general 1,500, other
1,000, code 500, math 300, writing 200.

Filters: non-empty answer, no refusal, paraphrase Jaccard < 0.85 vs prompt and
vs other paraphrases, language match.

Gate: ≥10 points unseen-prompt improvement over the 1.2k baseline; stop if the
curve flattens.

## Stage 4 — Integer reranker

Training data:

- positives: held-out paraphrase → original prompt; paraphrase → same answer
  cluster.
- hard negatives: top-10 wrong docs from BM25, pooled signature, and MaxSim;
  same-group negatives.

Features (~20): lexical field coverage, IDF overlap, Dice/BM25, pooled
semantic, MaxSim mean/max, count of strong query-term matches, OOV coverage,
group match, answer-type match, doc length, origin/field, top-1 vs top-2
margin.

Model: logistic regression or small GBDT; export Q16 weights. Split by prompt,
5-fold cross-validation. Inference: ~20-dimensional integer dot product or
tree traversal.

Gate: +3 points precision at fixed coverage, or +10% coverage at fixed
precision.

## Stage 5 — Abstention and browser

- Calibrate threshold on validation for answered precision ≥ 0.8 (or chosen
  target), maximize coverage.
- Chat Tree: if below threshold, say “I don’t have a confident branch for
  that,” and show nearest branches collapsed/greyed as low-confidence.
- Measure query latency and asset size on the phone; target <200 ms and
  <50 MB for the 10k-doc teacher corpus.
- 80k index: keep pooled signatures + MaxSim reranking if full per-term
  storage is too large.

## Evaluation commands (to be created)

```sh
# Stage 0 splits
python3 experiments/chat_trie/make_generalization_splits.py

# Stage 1 retrieval v2 + ablations
python3 experiments/chat_trie/retrieval_v2.py \
  --data-dir experiments/chat_trie/data/bench/unseen \
  --eval experiments/chat_trie/data/bench/teacher-unseen-eval.jsonl \
  --fields prompt,paraphrase,answer --stem --lexical dice \
  --out experiments/chat_trie/artifacts/v2-unseen.jsonl
```

## Log

- 2026-12-04: Plan written. Starting Stage 0 (frozen splits) and Stage 1
  (answer fields, stemming, symmetric lexical score). No browser changes until
  offline metrics improve.
- 2026-12-04: Stage 0 complete. Splits written under `data/bench/`. Stage 1
  first pass complete in `retrieval_v2.py`: answer fields + stemming + Dice
  keep paraphrase top-1 ~91%, but unseen-prompt F1 is only ~0.08 and group
  ~50%. The paraphrase metric is saturated; unseen retrieval is the target.
  Next: token-level MaxSim, more teacher data, and a 3B teacher speed test.
- 2026-12-04: Qwen2.5-3B/1.5B GPTQ and Qwen3-4B AWQ exist. Benchmarking the
  3B against the 7B on a 20-prompt smoke before scaling the data factory.
- 2026-12-04: MaxSim implemented; unseen F1 0.088 → 0.093 only. T4 capacity is
  temporarily unavailable (`Service Unavailable`); L4/G4/A100 are not entitled
  on this account. Teacher script now supports `PARAPHRASES=N`, and
  `teacher-prompts-v2-5k.jsonl` (4,999 prompts) is ready. `merge_teacher_jsonl.py`
  merges checkpoint shards by id, keeping the richest paraphrase set.
- 2026-12-04: Running the data-scale check: the 240 unseen prompts against the
  80k base corpus with those 240 prompt texts removed. This tests whether
  corpus size, not the retriever, is the ceiling.
- 2026-12-04: Fixed a leakage bug in the 5k prompt pool. Exclusion is now
  whitespace-normalized; the pool has zero overlap with the 240 held-out
  prompts and the existing 1,200 teacher prompts. Coverage proxy for the 5k
  pool against the held-out prompts: mean nearest Word2Bits similarity 798,
  same-group 47.1%, similarity ≥850 only 8.8%. Random 5k may not be dense
  enough; a larger corpus or diversity-aware selection is likely needed.
- 2026-12-04: Data-scale sweep complete. 10k base raises unseen F1 at conf≥0.5
  from 0.23 (960 teacher) to 0.43; hybrid 10k+teacher gives 0.45 at 8%
  coverage. 80k gives 0.31 at 18% coverage but more noise. Shipped the hybrid
  Chat Tree asset: 11,701 docs, 25,107 words, 17.3 MB, abstain threshold 0.45.
  Browser-verified exact hit, correct “reverse a list”, and abstention on
  “center a div” / “capital of Australia”.
- 2026-12-04: Colab check: no active sessions remain; explicit stops for
  `chat-teacher`, `chat-teacher-3b`, `chat-teacher-G4`, `chat-teacher-A100`
  found nothing. T4 assignment still returns `Service Unavailable`; the 3B
  smoke and 5k data factory are blocked on capacity/quota, not on code.
