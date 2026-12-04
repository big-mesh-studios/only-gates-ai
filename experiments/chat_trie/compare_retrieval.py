#!/usr/bin/env python3
"""Compare retrieval artifacts on the same first-N eval prompts.

    python3 experiments/chat_trie/compare_retrieval.py \
      experiments/chat_trie/artifacts/retrieval-80k-400k256-router.jsonl \
      experiments/chat_trie/artifacts/retrieval-teacher-100.jsonl --first 100
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List


def load(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--first", type=int, default=100)
    args = parser.parse_args()

    for path in args.artifacts:
        rows = load(path)[: args.first]
        if not rows:
            continue
        n = len(rows)
        f1 = sum(row.get("f1", 0.0) for row in rows) / n
        group = sum(
            1 for row in rows if row.get("nearest_group") == row.get("true_group")
        ) / n
        router = sum(
            1 for row in rows if row.get("predicted_group") == row.get("true_group")
        ) / n
        sources = Counter(str(row.get("nearest_origin", "base")) for row in rows)
        print(
            f"{path.name:52s} n={n:3d} F1={f1:.3f} "
            f"top1-group={group:.1%} router={router:.1%} "
            f"sources={dict(sources)}"
        )


if __name__ == "__main__":
    main()
