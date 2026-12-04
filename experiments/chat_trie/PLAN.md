# Plan: Soft Chat Trie (matmul-free, integer-only, phone CPU)

Status: Phase 0/1 complete; semantic retrieval added; Qwen-7B teacher run
complete (1,200 answers + 1,173 paraphrases in ~21 T4 minutes); Chat Tree web
tab shipped. The next phase is tracked in `GENERALIZATION_PLAN.md`: unseen
prompt splits, answer fields, token-level MaxSim, a larger checkpointed teacher
set, an integer reranker, and calibrated abstention.

25M-token OpenHermes + source-router reranker did **not** produce useful chat
(mean token F1 ~0.17). Expanding Word2Bits from 4k/64 to 400k/256 raised content
coverage 34% → 86% and first-100 F1 0.139 → 0.167; routing raised top-1 group
match 60% → 76%, but not answer overlap. The teacher corpus retrieves its own
held-out paraphrases at **90.3% top-1**, which makes a useful 2.3 MB browser
demo, but 1,173 docs are only 1.4% of the 82k index, so the 80k result is
unchanged. Next lever: a 10k+ teacher set or a learned reranker, not more count
tokens.

This file is the durable plan. Phase 0 results are in `REPORT.md`; usage is in
`README.md`.

## Objective

Build a **matmul-free, integer-only conversational model** that runs on a
single phone CPU, using a context trie / suffix-array count model rather than a
transformer. It is a research curiosity, not a GPT competitor.

The model should answer a fairly wide variety of familiar prompts. Predictable
answers are acceptable. No large matrix multiplications, no GPU at inference.
Target artifact: ideally ≤100 MB compressed, larger acceptable; ≤1 GB RAM.
Research artifact only for now; multiturn is in scope.

## Decisions locked

- **Structures:** spike both, then pick. Phase 0 showed the suffix array is the
  scalable structure; the explicit trie is a fast short-context cache.
- **Data:** native OpenHermes responses for bulk + a Qwen-distilled subset for
  paraphrases/style.
- **Retrieval:** prompt retrieval + integer context mixture.
- **Teacher:** Qwen2.5-7B-Instruct 4-bit on a Colab T4, resumable.
- **Compression:** gzip/zstd at the end; decompress once into RAM.
- **Inference:** native C on the phone first; browser/WASM only if justified.

## Phase 0 results (done)

Sample: 8,000 OpenHermes 2.5 conversations, 2,669,585 train tokens, 32,768
word/punctuation vocabulary, 1.09% OOV, 100 held-out conversations.

| Metric | Suffix array | Explicit trie (d6) |
|---|---:|---:|
| Tokens indexed | 2.55M | 2.55M |
| Nodes | — | 7,779,567 |
| Uncompressed | 14.7 MB | 280 MB |
| gzip -9 | 10.2 MB | 71 MB |
| zstd -19 | 9.5 MB | 59 MB |
| Native greedy | 39,738 tok/s | 827,858 tok/s |
| Process + load | ~80 ms | 132 ms |
| Context | arbitrary + backoff | depth 6 |

Quality: SA backoff matches ~1.5–2.4 tokens of held-out prompts and produces
word salad; d6 trie falls back to canned frequent contexts; retrieval-only is
coherent but often answers the wrong question. Word2Bits semantic retrieval
improves topic, not intent. The binding constraint is retrieval precision +
corpus size, not decoding speed.

Files: `fetch_openhermes.py`, `tokenize_sample.py`, `build_pair_corpus.py`,
`make_eval_prompts.py`, `build_sa.c`, `build_chat_trie.cpp`, `chat_cli.c`,
`chat_sa_cli.c`, `spike_sa.py`.

## Phase 1: 25–50M tokens + source-router reranker

### 1.1 Data

- Fetch ~80,000 OpenHermes conversations (~25M word tokens) with the
  datasets-server rows API, spread offsets, concurrent but polite.
- If 25M is not enough, extend to ~150,000 conversations (~50M tokens).
- Normalize to `{id, source, system, messages}`.
- Keep `source` (or `category`) for the router; group noisy labels into ~10–20
  topic groups with keyword rules (code, math, general instruction, roleplay,
  biography, safety, other).
- Split: 25–50M tokens train, 500 held-out conversations, 200 eval prompts.
- Tokenizer: 32k word/punctuation for the spike; final BPE later.

### 1.2 Source router

- Integer multinomial Naive Bayes (Q16 log probabilities) over prompt content
  words → topic group.
- Train on the sampled corpus; evaluate accuracy per group and overall.
- At inference: predict top group; retrieve within that group. If the group is
  small or confidence is low, fall back to all groups.
- Optional second feature: Word2Bits source-group centroid.

### 1.3 Retrieval + reranker

- Index every prompt→response pair.
- Cheap lexical score: IDF-weighted content-word overlap, normalized by query
  and document weight.
- Semantic score: 64-bit Word2Bits majority signature, XOR + popcount.
- Source prior: + bonus if the pair is in the predicted group.
- Two-stage retrieval:
  1. cheap top-100 within the predicted group (or all groups on fallback);
  2. rerank with the combined integer score.
- Confidence threshold: if the best score is low, return a safe fallback
  instead of a confident wrong answer.
- Evaluate top-1/top-5 source match, lexical/semantic score, and 20 qualitative
  examples. Qwen-7B judge can be added on T4 later.

### 1.4 Suffix array at scale

- Pair corpus: `<|user|>prompt<|assistant|>response<|end|><|doc|>`.
- Build with `libsais`; expected 25M tokens ~150 MB uncompressed (tokens 50 MB +
  SA 100 MB), 50M ~300 MB. Fits 1 GB RAM; compressed larger than 100 MB.
- Native C SA generator with backoff; measure tokens/sec at 25M and 50M.
- Explicit trie d6 at 25M would be ~2.8 GB uncompressed; do not build it for
  the primary. Keep the trie as a small hot-cache/hybrid later.

### 1.5 Decoding and mixture

- Backoff from max context to unigram; cap range scans; precompute unigram.
- Mixture: retrieved response tokens at each step, weighted by reranker score;
  normalize SA counts to a fixed scale so short-context ranges do not dominate.
- Ban role/control tokens; stop at `<|end|>`.
- Later: copy slots for numbers/names/quoted strings; multiturn context.

### 1.6 Acceptance / go-no-go

- Source router accuracy materially above majority (report per group).
- Top-1 retrieval source match improves versus no router.
- Qualitative answers on 20 held-out prompts are mostly on-topic/coherent, even
  if not exact.
- If 25–50M tokens still produce word salad and irrelevant retrieval, conclude
  that this model class is a retrieval demo, not a chat model. That is a valid
  outcome.

## Phase 2: Qwen teacher + multiturn (active)

- Qwen2.5-7B-Instruct GPTQ-Int4 (vLLM) on a Colab T4, Transformers +
  bitsandbytes 4-bit as fallback. Resumable, sharded, `--max-minutes`.
- 1,200 stratified prompts, weighted to the weak groups: factual 350, general
  350, other 250, code 120, math 80, writing 50.
- Per prompt the teacher returns one concise answer and one self-contained
  paraphrase. The merge replaces the base pair for an exact prompt and adds the
  paraphrase as a new retrieval document.
- Evaluate the merged corpus on the same 500 held-out conversations; report
  token F1, top-1 group, and how often the nearest row is teacher-origin.
- Then: copy slots, multiturn role/context, confidence fallback.
- Demo: a "Chat Tree" web tab fed by the merged corpus, after the teacher run.

## Metrics

- Retrieval: source-match@1, lexical/semantic score, top-5 recall proxies.
- Quality: Qwen-as-judge 1–5 on 200 prompts; human spot checks; repetition,
  refusal, truncation, average length.
- Speed: tokens/sec, CPU time/token, peak RSS, decompression time, 60 s
  sustained run.
- Artifact: uncompressed bytes, gzip/zstd bytes, load time.
- Ablations: router on/off, semantic weight, top-k, source grouping, context
  depth, confidence threshold.

## Risks

- 25–50M tokens is still a small fraction of OpenHermes; retrieval may stay
  imprecise.
- Source labels are noisy; grouping rules may be wrong.
- Word2Bits covers only ~60% of content words; domain terms are OOV.
- SA is space-efficient but compresses poorly; 50M tokens will exceed 100 MB
  compressed. Host the artifact.
- Build memory for 50M-token SA is 2–3× artifact; build on laptop/Colab CPU.
- Safety/licensing: OpenHermes mixed licenses; filter, disclaim, do not
  redistribute raw data.

## Repo layout

```
experiments/chat_trie/
  PLAN.md                 this file
  REPORT.md               Phase 0 results
  README.md               quick start
  fetch_openhermes.py     sample via datasets-server
  tokenize_sample.py      word vocab + train stream + pairs
  build_pair_corpus.py    prompt/response stream
  make_eval_prompts.py    binary prompts for CLIs
  source_router.py        integer NB source router (Phase 1)
  retrieval.py            IDF + Word2Bits + reranker (Phase 1)
  build_sa.c              libsais SA builder
  build_chat_trie.cpp     explicit d6 trie builder
  chat_cli.c              native trie CLI
  chat_sa_cli.c           native SA CLI
  spike_sa.py             Python SA + retrieval reference
  data/ artifacts/ build/ generated (gitignored)
```

## Log

- 2026-12-04: Phase 0 complete. 8k conversations, 2.67M tokens. SA 9.5 MB
  zstd / 39.7k tok/s; d6 trie 59 MB zstd / 828k tok/s. Quality negative:
  retrieval, not decoding, is the bottleneck. Phase 1 started: scale to
  25–50M tokens and add source-router reranking.
- 2026-12-04: Phase 1 spike complete. 80k conversations, 27.5M tokens,
  80,011 pairs, 500 eval. SA 152 MB uncompressed / 105 MB zstd / 32.4k tok/s.
  Router eval group accuracy 66.5%; top-1 true-group 67.5% router vs 64.0% no
  router; mean token F1 0.166 router vs 0.171 no router. 10× data improved F1
  only ~0.03. Verdict: no-go for chat; the 100 MB artifact is feasible but the
  model is a retrieval demo. Next: larger Word2Bits vocabulary / Qwen
  paraphrases / a learned reranker, not more count tokens.
- 2026-12-04: Semantic retrieval added. Built 50k/256 (2.1 MB) and 400k/256
  (17.2 MB) Word2Bits assets from the full 400K file. Eval content coverage
  34.1% → 71.5% → 86.2%. Same first 100 prompts: F1 0.139 (4k/64, no router),
  0.148 (4k/64, router), 0.157 (50k/256), 0.166 (400k/256 no router),
  0.167 (400k/256 router); top-1 true-group 76.0% with router. Router eval
  accuracy 68.2%. Semantic expansion is the best lever so far; routing improves
  topical match but not answer overlap. Still retrieval, not chat. 400k asset
  makes the compressed bundle ~122 MB; 50k gives ~107 MB.
- 2026-12-04: Teacher stage started. Selected 1,200 stratified prompts
  (`select_teacher_prompts.py`), wrote `scripts/chat_trie_teacher_colab.py`
  (vLLM GPTQ → Transformers 4-bit fallback, shards/resume/smoke/max-minutes,
  answer + paraphrase), and added `merge_teacher_pairs.py`,
  `compare_retrieval.py`, `evaluate_teacher_pairs.sh` for the before/after
  comparison. Created Colab session `chat-teacher` on a T4 (Python 3.13,
  torch 2.14.1+cu130).
- 2026-12-04: Teacher run complete. vLLM 0.34 needed
  `VLLM_ENABLE_V1_MULTIPROCESSING=0` (Jupyter spawn) and the CUTLASS DSL path
  registered after `nvidia-cutlass`. Two shards of 600 prompts: 1,200/1,200
  answers, 1,173 paraphrases, 27 near-duplicate echoes dropped, ~21 min at
  ~107 tok/s, no failed answers. Merged into 80k: 82,384 docs, first-100 F1
  0.165 vs 0.167, teacher-origin 1/100 (dilution, not quality). Teacher-only
  paraphrase holdout: 90.3% top-1 (code/math 97.5%, factual 93.6%, other 91.7%,
  general 83.6%, writing 76.6%).
- 2026-12-04: Chat Tree tab shipped. `build_chat_tree_demo.py` emits 2,373
  docs + 9,315-word/256-bit vocab in 2.3 MB; `ChatTreePanel.tsx` and
  `chatTree.ts` do lexical + centered XOR/popcount retrieval in the browser,
  show the ranked branches, and let the user swap the reply branch. Fetch fixed
  a big-endian hex word-order bug that had zeroed exact-match semantics.
