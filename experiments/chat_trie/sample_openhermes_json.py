#!/usr/bin/env python3
"""Reservoir-sample OpenHermes conversations from the raw 1.9 GB JSON array.

The Hugging Face dataset ships as one pretty-printed JSON array
(`openhermes2_5.json`). Loading it with `json.load` would need several GB of
RAM, so this reads it line by line: top-level objects start at four-space
`    {` and end at four-space `    }` / `    },`. That is the file's actual
format, and the parser is bounded to the dataset's shape.

    python3 experiments/chat_trie/sample_openhermes_json.py \
      --rows 80000 --out experiments/chat_trie/data/openhermes-80k.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_openhermes import conversation_text  # noqa: E402

ROLE = {"human": "user", "gpt": "assistant", "system": "system"}


def iter_objects(path: Path) -> Iterable[Dict]:
    buffer: List[str] = []
    inside = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.rstrip("\n")
            if not inside:
                if stripped.startswith("    {") and stripped[4:].strip() == "{":
                    inside = True
                    buffer = [line]
                continue
            buffer.append(line)
            if (
                stripped.startswith("    }")
                and stripped[4:].strip() in ("}", "},")
            ):
                text = "".join(buffer).strip()
                if text.endswith(","):
                    text = text[:-1]
                try:
                    yield json.loads(text)
                except json.JSONDecodeError:
                    # A partially downloaded file can leave one bad object.
                    pass
                buffer = []
                inside = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path,
                        default=HERE / "data" / "openhermes2_5.json")
    parser.add_argument("--out", type=Path,
                        default=HERE / "data" / "openhermes-80k.jsonl")
    parser.add_argument("--rows", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows: List[Dict] = []
    seen = set()
    valid = 0
    for index, row in enumerate(iter_objects(args.input), 1):
        conversations = row.get("conversations") or []
        messages = []
        if row.get("system_prompt"):
            messages.append({"role": "system", "text": row["system_prompt"]})
        for turn in conversations:
            role = ROLE.get(str(turn.get("from", "")).lower())
            text = str(turn.get("value", ""))
            if role and text:
                messages.append({"role": role, "text": text})
        if not any(message["role"] == "user" for message in messages):
            continue
        if not any(message["role"] == "assistant" for message in messages):
            continue
        digest = hashlib.sha256(
            json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        record = {
            "id": row.get("id") or digest[:16],
            "source": row.get("source") or row.get("category") or "unknown",
            "system": row.get("system_prompt") or "",
            "messages": messages,
        }
        valid += 1
        if len(rows) < args.rows:
            rows.append(record)
        else:
            slot = rng.randrange(valid)
            if slot < args.rows:
                rows[slot] = record
        if index % 100_000 == 0:
            print(f"scanned {index:,}; valid {valid:,}; sample {len(rows):,}", flush=True)

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    chars = sum(len(message["text"]) for row in rows for message in row["messages"])
    turns = sum(len(row["messages"]) for row in rows)
    print(
        f"wrote {len(rows):,} rows, {chars:,} chars, {turns:,} turns -> {args.out}"
    )


if __name__ == "__main__":
    main()
