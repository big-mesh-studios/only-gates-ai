#!/usr/bin/env bash
# Merge teacher pairs and compare retrieval before/after on the same prompts.
#
#   BASE=experiments/chat_trie/data/80k \
#   TEACHER="experiments/chat_trie/data/teacher-pairs-*.jsonl" \
#     bash experiments/chat_trie/evaluate_teacher_pairs.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

BASE=${BASE:-experiments/chat_trie/data/80k}
OUT=${OUT:-experiments/chat_trie/data/80k-teacher}
TEACHER=${TEACHER:-experiments/chat_trie/data/teacher-pairs.jsonl}
WORD2BITS=${WORD2BITS:-experiments/chat_trie/data/word2bits/400k-256}
FIRST=${FIRST:-100}

# shellcheck disable=SC2086
python3 experiments/chat_trie/merge_teacher_pairs.py \
  --base-dir "$BASE" --teacher $TEACHER --out-dir "$OUT"

python3 experiments/chat_trie/retrieval.py \
  --data-dir "$OUT" --prompts "$FIRST" --top-k 5 --groups 3 \
  --semantic-weight 750 --group-bonus 200 \
  --word2bits-dir "$WORD2BITS" \
  --out "experiments/chat_trie/artifacts/retrieval-teacher-${FIRST}.jsonl"

python3 experiments/chat_trie/compare_retrieval.py \
  experiments/chat_trie/artifacts/retrieval-80k-400k256-router.jsonl \
  "experiments/chat_trie/artifacts/retrieval-teacher-${FIRST}.jsonl" \
  --first "$FIRST"
