#!/usr/bin/env python3
"""Merge teacher shards by prompt id, keeping the richest paraphrase set.

    python3 experiments/chat_trie/merge_teacher_jsonl.py \
      --out experiments/chat_trie/data/teacher-v2-5k.jsonl \
      experiments/chat_trie/data/teacher-v2-*.jsonl

Rows with the same id are deduplicated. A row with more usable paraphrases wins;
ties keep the later shard. The output is sorted by group then id for
reproducibility.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List


def paraphrases_of(row: Dict) -> List[str]:
    values = row.get("paraphrases")
    if isinstance(values, list):
        cleaned = [str(value).strip() for value in values if str(value).strip()]
        if cleaned:
            return cleaned
    single = str(row.get("paraphrase", "")).strip()
    return [single] if single else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shards", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths: List[str] = []
    for pattern in args.shards:
        expanded = sorted(glob.glob(pattern))
        paths.extend(expanded or [pattern])
    if not paths:
        raise SystemExit("no shards")

    merged: Dict[str, Dict] = {}
    for path in paths:
        count = 0
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                answer = str(row.get("answer", "")).strip()
                if not answer:
                    continue
                paraphrases = paraphrases_of(row)
                row["paraphrases"] = paraphrases
                row["paraphrase"] = paraphrases[0] if paraphrases else ""
                row_id = str(row.get("id"))
                previous = merged.get(row_id)
                if previous is None or len(paraphrases) >= len(previous["paraphrases"]):
                    merged[row_id] = row
                count += 1
        print(f"{path}: {count:,} rows")

    rows = sorted(
        merged.values(),
        key=lambda row: (str(row.get("group", "")), str(row.get("id", ""))),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    paraphrase_total = sum(len(row["paraphrases"]) for row in rows)
    print(
        f"merged {len(rows):,} unique prompts, "
        f"{paraphrase_total:,} paraphrases -> {args.out}"
    )


if __name__ == "__main__":
    main()
