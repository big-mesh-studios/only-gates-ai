#!/usr/bin/env bash
# Phase 1: 25–50M-token OpenHermes + source-router reranker.
#
# Prerequisites:
#   - experiments/chat_trie/data/openhermes-80k.jsonl (fetch_openhermes.py)
#   - experiments/chat_trie/build/build_sa (build_sa.c + libsais)
set -euo pipefail
cd "$(dirname "$0")/../.."

SCALE=${SCALE:-80k}
DATA="experiments/chat_trie/data/${SCALE}"
INPUT=${INPUT:-experiments/chat_trie/data/openhermes-${SCALE}.jsonl}

if [[ ! -f "$INPUT" ]]; then
  echo "missing $INPUT; run fetch_openhermes.py first" >&2
  exit 1
fi
if [[ ! -x experiments/chat_trie/build/build_sa ]]; then
  echo "missing experiments/chat_trie/build/build_sa" >&2
  exit 1
fi

python3 experiments/chat_trie/tokenize_sample.py \
  --input "$INPUT" --out-dir "$DATA" --vocab 32768 --eval-rows 500

python3 experiments/chat_trie/build_pair_corpus.py --data-dir "$DATA"

experiments/chat_trie/build/build_sa \
  "$DATA/pair-tokens.u16" "$DATA/pair.sa.u32" 32768

python3 experiments/chat_trie/make_eval_prompts.py --data-dir "$DATA"

WORD2BITS_DIR=${WORD2BITS_DIR:-experiments/chat_trie/data/word2bits/400k-256}
EXTRA=()
if [[ -d "$WORD2BITS_DIR" ]]; then
  EXTRA=(--word2bits-dir "$WORD2BITS_DIR")
fi

python3 experiments/chat_trie/retrieval.py \
  --data-dir "$DATA" --prompts 200 --top-k 5 --groups 3 \
  --semantic-weight 750 --group-bonus 200 "${EXTRA[@]}" \
  --out "experiments/chat_trie/artifacts/retrieval-${SCALE}.jsonl"

echo "Phase 1 retrieval complete: experiments/chat_trie/artifacts/retrieval-${SCALE}.jsonl"
