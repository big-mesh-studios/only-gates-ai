# Soft Chat Trie — Phase 0/1 spike report

Status: Phase 0 and Phase 1 complete. Phase 0 compared the structures on
2.67M tokens; Phase 1 scaled to 27.5M tokens and added the source-router
reranker. The result is a negative one for chat generation and a clear
structure decision: suffix array for scale, trie only as a hot cache.

## What was tested

| | |
|---|---|
| Data | 8,000 OpenHermes 2.5 conversations, spread across the split |
| Tokens | 2,669,585 train tokens; 2,549,652 prompt→response pair tokens |
| Vocabulary | 32,768 word/punctuation tokens, 1.09% OOV |
| Eval | 100 held-out conversations, last user turn + assistant role |
| Device | Termux/aarch64 phone, one native C thread |
| Structures | explicit context trie (depth 6) and suffix-array ∞-gram |
| Retrieval | IDF lexical overlap + 64-bit Word2Bits semantic signature |
| Compression | gzip -9 and zstd -19 |

This is a word-level spike, not the final BPE. The point was to compare the
structures and measure the idea, not to ship a tokenizer.

## Size and speed

| Metric | Suffix array | Explicit trie (d6) |
|---|---:|---:|
| Tokens indexed | 2.55M | 2.55M |
| Nodes / states | — | 7,779,567 |
| Uncompressed | 14.7 MB | 280 MB |
| gzip -9 | 10.2 MB | 71 MB |
| zstd -19 | **9.5 MB** | **59 MB** |
| Native greedy speed | **39,738 tok/s** | **827,858 tok/s** |
| Process + load | ~80 ms | 132 ms (280 MB) |
| Context | arbitrary depth, backoff | depth 6 |

The trie is **~21× faster** but **~19× larger** uncompressed and **~6× larger**
after zstd. At 100 MB compressed, the SA indexes roughly **26M tokens**; the
trie indexes roughly **4.3M tokens** at d6. For a 1 GB-RAM target, the SA is the
only structure that scales to the full OpenHermes corpus; the trie is a hot
cache, not the corpus.

A 40k tok/s suffix array is already far above reading speed. The trie's 828k
tok/s is impressive but not needed for chat; the trie's space cost is the
problem.

## Quality

Held-out generation does not work yet:

- **Suffix-array backoff** matches only ~1.5–2.4 tokens of a held-out prompt,
  because the sample is 0.8% of OpenHermes and every prompt is nearly unique.
  The next-token mixture is then dominated by short-context noise: grammatical
  fragments and word salad.
- **Explicit trie d6** falls back to frequent contexts and produces a small set
  of canned openings across unrelated prompts. Examples:
  - “Ramsey number R(5,5)” → “to find the area of the sector…”
  - “Create a function that calculates average marks” → “the Ramsey number…”
  - “Global warming” → “the Ramsey number…”
- **Retrieval-only** is much more coherent, but often answers the wrong
  question. Word2Bits semantic retrieval improves the topic match (for example
  a machine-learning prompt retrieves a machine-learning tutorial), but not
  factuality or the specific intent.

Representative retrieval results:

| Prompt | Nearest retrieved answer | Verdict |
|---|---|---|
| machine-learning advantages | ML classification tutorial | topical, wrong task |
| Ramsey R(4,3) | Ramsey R(3,3) | right topic, wrong number |
| Node.js contact API | SQL schema example | domain-adjacent, wrong language |
| Brian Lee football bio | Mike Nichols obituary | wrong person |
| clique number of graph G | clique number of another graph | right template, wrong graph |

The bottleneck is **retrieval precision and corpus coverage**, not the
decoder's arithmetic.

## Compression findings

- The suffix array is a permutation; it compresses poorly (14.7 MB → 9.5 MB,
  ~1.5×). The token stream compresses ~2×; the SA itself ~1.35×.
- The packed trie compresses well (280 MB → 59 MB, ~4.7×) because parent,
  offset, and count arrays are redundant.
- A 100 MB compressed artifact is therefore possible with either structure, but
  it buys ~26M tokens of SA corpus versus ~4.3M tokens of d6 trie corpus.
- A 1 GB-RAM SA can hold ~170M tokens uncompressed; compressed it will exceed
  100 MB, so hosting matters more than RAM for the large corpus.

## Phase 1: 25M tokens + source-router reranker

Sample: 80,000 conversations reservoir-sampled from the full OpenHermes file;
27,534,441 train tokens, 80,011 prompt→response pairs, 500 held-out
conversations, 32,768 vocabulary, 2.05% OOV.

| Metric | Value |
|---|---:|
| Pair tokens | 27.5M |
| Tokens file | 51 MB |
| Suffix array | 101 MB (152 MB total uncompressed) |
| gzip -9 | 113 MB |
| zstd -19 | **105 MB** |
| Native SA speed | **32,406 tok/s** |
| 500 prompts / 15,039 tokens | 464 ms |
| Router eval group accuracy | 66.5% |
| Top-1 true-group, router | 67.5% |
| Top-1 true-group, no router | 64.0% |
| Mean token F1, router | 0.166 |
| Mean token F1, no router | 0.171 |

The 10× data increase moved mean token F1 from 0.142 (8k) to ~0.17 (80k). The
source router improves group match (67.5% vs 64.0%) but not answer overlap
(0.166 vs 0.171). Filtering to the predicted group can exclude a relevant pair
from another group.

Qualitative examples remain topical-but-wrong:

- PL/SQL procedure → relational-algebra expression.
- Python logging format → MySQL `DATE_FORMAT`.
- G7 news report → diet-study Q&A.
- Tweet sentiment → a different sentiment review (sometimes right, often wrong).
- Todd Wash coach bio → a different football player's bio.

### Semantic retrieval: Word2Bits expansion

The bundled 4k/64 Word2Bits subset covered only **34.1%** of the 80k eval
content words. I built compact assets from the full 400K-word Word2Bits file:

| Asset | Words | Bits | Size | Eval coverage |
|---|---:|---:|---:|---:|
| bundled subset | 4,096 | 64 | ~0.9 MB | 34.1% |
| compact | 50,000 | 256 | 2.1 MB | 71.5% |
| compact | 399,940 | 256 | 17.2 MB (13 MB vectors) | **86.2%** |

Same first 100 eval prompts:

| Config | Top-1 true-group | Mean token F1 |
|---|---:|---:|
| 4k/64, no router | 63.0% | 0.139 |
| 4k/64, router | 74.0% | 0.148 |
| 50k/256, no router | 70.0% | 0.157 |
| 400k/256, no router | 60.0% | 0.166 |
| **400k/256, router** | **76.0%** | **0.167** |

The source router itself is 68.2% accurate on the 500 eval conversations:
code 79.3%, math 76.1%, writing 77.1%, general 63.5%, factual 56.1%, other
50.5%. Routing clearly improves topical match (76% vs 60%), but not answer
overlap; the semantic vocabulary does the real work.

Semantic expansion is the best lever so far: **F1 0.139 → 0.167** and coverage
34% → 86%. It is still retrieval, not chat. The 400k asset pushes the compressed
bundle to ~122 MB with the 105 MB SA; the 50k asset gives ~107 MB if size matters
more than the last ~0.01 F1.

**Phase 1 verdict:** no-go for chat. The 100 MB compressed target is achievable
at ~25M tokens (105 MB zstd; ~107 MB with 50k Word2Bits), but the model is a
retrieval demo, not a conversational model. More count tokens alone are
unlikely to fix it; the next lever is teacher paraphrases or a learned reranker,
not the decoder or another count token.

### Qwen-7B teacher + Chat Tree

Teacher: `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` on a Colab T4, vLLM 0.34 with the
engine core in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`). Prompt set:
1,200 stratified OpenHermes prompts weighted to the weak groups — factual 350,
general 350, other 250, code 120, math 80, writing 50 — split into two shards.

| Metric | Value |
|---|---:|
| Prompts answered | 1,200 / 1,200 |
| Usable paraphrases | 1,173 (27 near-duplicates dropped) |
| Wall time | ~21 min (two shards) |
| Throughput | ~107 tok/s (answer + paraphrase) |
| Failed answers | 0 |

Merging the teacher pairs into the 80k corpus (82,384 docs: 80,011 base + 1,200
replacements + 1,173 paraphrase docs) barely moves the held-out evaluation:

| Config | Mean token F1 | Top-1 true group | Router |
|---|---:|---:|---:|
| 80k, 400k/256, router | 0.167 | 76.0% | 73.0% |
| 80k + teacher, 400k/256, router | 0.165 | 77.0% | 74.0% |

Only 1/100 nearest rows came from the teacher set. That is dilution, not a
quality verdict: 1,173 new documents are 1.4% of an 82k index.

The teacher corpus is much stronger when it **is** the index. Indexing the
1,200 original prompts and querying with the 1,173 held-out paraphrases gives
**90.3% top-1** (centered 256-bit semantic, semantic weight 400). Per group:
code 97.5%, math 97.5%, factual 93.6%, other 91.7%, general 83.6%, writing
76.6%.

The **Chat Tree** tab now ships a hybrid index: 10k OpenHermes pairs plus the
1,200 teacher prompts and paraphrases, **11,701 documents**, a 25,107-word /
256-bit vocabulary, **17.3 MB** of static assets, and lexical + XOR/popcount
retrieval entirely in the browser.

Generalization was measured on 240 prompts held out by whole prompt id. The
teacher-only index is too sparse; a 10k base index is the precision sweet spot:

| Index | Overall F1 | F1 @ conf≥0.5 | Coverage @0.5 |
|---|---:|---:|---:|
| 960 teacher prompts | 0.088 | 0.232 | 3.3% |
| 10k OpenHermes base | 0.084 | 0.428 | 8.0% |
| 10k base + 960 teacher | 0.091 | **0.452** | 8.0% |
| 80k OpenHermes base | **0.117** | 0.314 | **18.0%** |

At a 0.45 confidence threshold the hybrid tab answers exact prompts at 100%,
answers “reverse a list in Python” at 83%, and abstains on “center a div in
CSS” (42%) and “capital of Australia” (43%). This is still retrieval, not
generation, but it no longer guesses when the corpus is out of scope.

## Conclusion

**No-go for chat at 25M tokens.** The failure is informative:

1. The trie/SA backoff is not the model; **retrieval is**.
2. Scaling from 8k to 80k conversations (2.67M → 27.5M tokens) moved mean token
   F1 only from 0.142 to ~0.17. The source router improved group match
   (67.5% vs 64.0%) but not answer overlap (0.166 vs 0.171).
3. Speed and size are **not** the blockers: the 25M-token SA is 152 MB
   uncompressed / **105 MB zstd** and runs at **32.4k tok/s** on the phone.
   The 100 MB compressed target is essentially met at this scale.
4. The suffix array is the right primary structure; the explicit trie is a
   short-context hot cache, not the corpus.

**Semantic retrieval was the right next lever, and the teacher is a demo
lever.** Expanding Word2Bits from 4k/64 to 400k/256 raised content coverage
34% → 86% and first-100 F1 0.139 → 0.167 without any matmul. The Qwen teacher
then produced 1,200 concise answers + 1,173 paraphrases in ~21 T4 minutes; that
is enough for a 2.3 MB teacher-only demo with 90.3% paraphrase hit@1, and for a
17.3 MB hybrid demo with 11,701 docs that reaches ~0.45 F1 at 8% coverage on
held-out prompts. The 10k-vs-960 comparison shows data coverage is the main
lever; a 10k+ teacher set and a learned reranker are next. Do not build a 1 GB
trie for this.

## Reproduce

Phase 1 (25M tokens):

```sh
# Download the full 1.9 GB JSON once, then reservoir-sample 80k conversations.
curl -L -o experiments/chat_trie/data/openhermes2_5.json \
  https://huggingface.co/datasets/teknium/OpenHermes-2.5/resolve/main/openhermes2_5.json
python3 experiments/chat_trie/sample_openhermes_json.py \
  --rows 80000 --out experiments/chat_trie/data/openhermes-80k.jsonl

# Optional semantic asset (download the Word2Bits archive first; see
# third-party/word2bits/README.md).
python3 experiments/chat_trie/word2bits.py \
  --archive experiments/chat_trie/data/word2bits/w2b.tar.gz \
  --out experiments/chat_trie/data/word2bits/400k-256 \
  --words 400000 --bits 256

# Tokenize -> pair corpus -> suffix array -> eval prompts -> retrieval.
SCALE=80k INPUT=experiments/chat_trie/data/openhermes-80k.jsonl \
  bash experiments/chat_trie/run_phase1.sh
```

Phase 0 (2.67M tokens, the structure comparison):

```sh
# 1. Fetch 8k OpenHermes conversations (datasets-server rows API).
python3 experiments/chat_trie/fetch_openhermes.py --rows 8000

# 2. Word-level tokenizer, pair corpus, eval prompts.
python3 experiments/chat_trie/tokenize_sample.py
python3 experiments/chat_trie/build_pair_corpus.py
python3 experiments/chat_trie/make_eval_prompts.py

# 3. Suffix array (libsais; adjust the path).
LIBSAIS=/path/to/libsais
gcc -O3 -march=native -I"$LIBSAIS/include" \
  experiments/chat_trie/build_sa.c "$LIBSAIS/src/libsais.c" \
  -o experiments/chat_trie/build/build_sa
experiments/chat_trie/build/build_sa \
  experiments/chat_trie/data/pair-tokens.u16 \
  experiments/chat_trie/data/pair.sa.u32 32768

# 4. Explicit trie.
g++ -O3 -march=native -std=c++17 \
  experiments/chat_trie/build_chat_trie.cpp \
  -o experiments/chat_trie/build/build_chat_trie
experiments/chat_trie/build/build_chat_trie \
  experiments/chat_trie/data/pair-tokens.u16 \
  experiments/chat_trie/data/chat-trie-d6.bin 6

# 5. Native benchmark CLIs.
gcc -O3 -march=native -Isrc experiments/chat_trie/chat_cli.c \
  src/soft_trie.c -o experiments/chat_trie/build/chat_cli
gcc -O3 -march=native -Isrc experiments/chat_trie/chat_sa_cli.c \
  -o experiments/chat_trie/build/chat_sa_cli

experiments/chat_trie/build/chat_cli \
  experiments/chat_trie/data/chat-trie-d6.bin \
  experiments/chat_trie/data/eval-prompts.bin \
  experiments/chat_trie/data/trie-out.bin 32 1 6 0,1,2,3,4,5

experiments/chat_trie/build/chat_sa_cli \
  experiments/chat_trie/data/pair-tokens.u16 \
  experiments/chat_trie/data/pair.sa.u32 \
  experiments/chat_trie/data/eval-prompts.bin \
  experiments/chat_trie/data/sa-out.bin 32 1 6 0,1,2,3,4,5

# 6. Retrieval / quality spike.
python3 experiments/chat_trie/spike_sa.py --pair \
  --prompts 10 --max-new 32 --top-k 5 --semantic-weight 700
```

`data/`, `artifacts/`, and `build/` are generated and gitignored.
