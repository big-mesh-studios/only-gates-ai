#!/usr/bin/env python3
"""Tokenize the OpenHermes sample for the chat-trie spike.

The spike uses a compact word/punctuation vocabulary, not the final BPE. That
keeps the data pipeline dependency-free on Termux and makes the suffix-array
and trie comparisons about the structures, not the tokenizer.

Outputs under data/:
  vocab.json          token strings; id = index
  train-tokens.u16    concatenated training token stream
  pairs.jsonl         (prompt text, response text, context ids, response ids)
  eval.jsonl          held-out conversations/pairs
  stats.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

SPECIALS = [
    "<pad>",
    "<unk>",
    "<|doc|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]
ROLE_TOKEN = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z0-9]")


def tokenize(text: str) -> List[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def detokenize(tokens: Iterable[str]) -> str:
    """Rough word/punctuation detokenizer for the spike output."""
    out = ""
    no_space_before = set(".,!?;:)]}%'\"")
    no_space_after = set("([{$#@")
    for token in tokens:
        if not out:
            out = token
            continue
        if token in no_space_before:
            out += token
        elif out[-1] in no_space_after:
            out += token
        else:
            out += " " + token
    return out


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "openhermes-sample.jsonl")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--eval-rows", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    rows = list(iter_jsonl(args.input))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    eval_rows = rows[: args.eval_rows]
    train_rows = rows[args.eval_rows :]

    counts: Counter = Counter()
    for row in train_rows:
        for message in row["messages"]:
            counts.update(tokenize(message["text"]))
    body = args.vocab - len(SPECIALS)
    vocab = list(SPECIALS) + [
        token for token, _ in counts.most_common(body)
    ]
    token_to_id = {token: index for index, token in enumerate(vocab)}
    unk_id = token_to_id["<unk>"]

    def encode_text(text: str) -> List[int]:
        return [token_to_id.get(token, unk_id) for token in tokenize(text)]

    def row_stream(row: Dict) -> List[int]:
        stream = [token_to_id["<|doc|>"]]
        for message in row["messages"]:
            role = message["role"]
            role_token = ROLE_TOKEN.get(role)
            if role_token is None:
                continue
            stream.append(token_to_id[role_token])
            stream.extend(encode_text(message["text"]))
            if role == "assistant":
                stream.append(token_to_id["<|end|>"])
        return stream

    def row_pairs(row: Dict) -> List[Dict]:
        history: List[int] = [token_to_id["<|doc|>"]]
        pairs: List[Dict] = []
        messages = row["messages"]
        for index, message in enumerate(messages):
            role = message["role"]
            role_token = ROLE_TOKEN.get(role)
            if role_token is None:
                continue
            history.append(token_to_id[role_token])
            text_ids = encode_text(message["text"])
            if role == "user" and index + 1 < len(messages) and messages[index + 1]["role"] == "assistant":
                context = history + text_ids + [token_to_id["<|assistant|>"]]
                answer = encode_text(messages[index + 1]["text"]) + [token_to_id["<|end|>"]]
                pairs.append({
                    "prompt_text": message["text"],
                    "response_text": messages[index + 1]["text"],
                    "source": row.get("source", "unknown"),
                    "context_ids": context,
                    "response_ids": answer,
                })
            history.extend(text_ids)
            if role == "assistant":
                history.append(token_to_id["<|end|>"])
        return pairs

    train_stream: List[int] = []
    train_pairs: List[Dict] = []
    for row in train_rows:
        train_stream.extend(row_stream(row))
        train_pairs.extend(row_pairs(row))
        train_stream.append(token_to_id["<|doc|>"])

    eval_pairs: List[Dict] = []
    for row in eval_rows:
        pairs = row_pairs(row)
        if pairs:
            last = pairs[-1]
            eval_pairs.append({
                "id": row.get("id"),
                "source": last["source"],
                "prompt_text": last["prompt_text"],
                "response_text": last["response_text"],
                "context_ids": last["context_ids"],
                "response_ids": last["response_ids"],
            })

    if max(train_stream) >= 65536:
        raise SystemExit("vocabulary is larger than uint16")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.asarray(train_stream, dtype=np.uint16).tofile(args.out_dir / "train-tokens.u16")
    with (args.out_dir / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in train_pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    with (args.out_dir / "eval.jsonl").open("w", encoding="utf-8") as handle:
        for pair in eval_pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")

    stats = {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "train_tokens": len(train_stream),
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "vocab": len(vocab),
        "oov_rate": (
            sum(1 for row in train_rows for message in row["messages"]
                for token in tokenize(message["text"]) if token not in token_to_id)
            / max(1, sum(1 for row in train_rows for message in row["messages"]
                          for _ in tokenize(message["text"])))
        ),
    }
    (args.out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
