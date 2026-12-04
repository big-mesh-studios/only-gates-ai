#!/usr/bin/env python3
"""Build a prompt->response pair stream for the chat-trie spike.

The full conversation stream is useful for multiturn later, but for the first
single-turn comparison it dilutes every prompt with a unique history. This
script keeps only the last user turn, the assistant role, and the response:

    <|user|> prompt <|assistant|> response <|end|> <|doc|> ...

The same vocabulary and pairs.jsonl are used, so the SA and trie spikes are
directly comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    data_dir = args.data_dir

    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    user_id = vocab.index("<|user|>")
    assistant_id = vocab.index("<|assistant|>")
    doc_id = vocab.index("<|doc|>")

    stream: List[int] = []
    pairs = 0
    with (data_dir / "pairs.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            pair = json.loads(line)
            context = pair["context_ids"]
            positions = [index for index, token in enumerate(context) if token == user_id]
            if not positions:
                continue
            prompt = context[positions[-1]:]
            if not prompt or prompt[-1] != assistant_id:
                continue
            stream.extend(prompt)
            stream.extend(pair["response_ids"])
            stream.append(doc_id)
            pairs += 1

    np.asarray(stream, dtype=np.uint16).tofile(data_dir / "pair-tokens.u16")
    print(f"wrote {data_dir / 'pair-tokens.u16'}: {len(stream):,} tokens, {pairs:,} pairs")


if __name__ == "__main__":
    main()
