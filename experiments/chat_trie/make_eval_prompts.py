#!/usr/bin/env python3
"""Write eval prompts in the binary form the native chat trie CLI expects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    end_id = vocab.index("<|end|>")
    banned = [
        vocab.index(token)
        for token in ("<pad>", "<unk>", "<|doc|>", "<|system|>", "<|user|>", "<|assistant|>")
        if token in vocab
    ]

    prompts = []
    meta = []
    with (data_dir / "eval.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            context = row["context_ids"]
            positions = [index for index, token in enumerate(context) if token == user_id]
            if not positions:
                continue
            prompt = context[positions[-1]:]
            if not prompt or prompt[-1] != assistant_id:
                continue
            prompts.append(prompt)
            meta.append({
                "id": row.get("id"),
                "source": row.get("source"),
                "prompt": row["prompt_text"],
                "reference": row["response_text"],
            })

    with (data_dir / "eval-prompts.bin").open("wb") as handle:
        for prompt in prompts:
            handle.write(len(prompt).to_bytes(4, "little"))
            np.asarray(prompt, dtype=np.uint16).tofile(handle)
    with (data_dir / "eval-prompts.jsonl").open("w", encoding="utf-8") as handle:
        for row in meta:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"wrote {len(prompts)} prompts; end={end_id}; banned="
        + ",".join(str(item) for item in banned)
    )


if __name__ == "__main__":
    main()
