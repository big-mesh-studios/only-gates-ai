#!/usr/bin/env python3
"""Keep only teacher samples that pass the task's Luau execution harness.

Teacher sampling is broad but noisy. Joining each sample to the original task
row (by id) gives its prelude/expected output, so the filter is the same
execution check used by the evaluator.

    python3 experiments/soft_trie/filter_samples.py \
      --tasks data/luau-tasks/train.jsonl \
      --samples experiments/soft_trie/artifacts/samples-0.jsonl \
      --out experiments/soft_trie/artifacts/samples-pass.jsonl \
      --luau-bin /path/to/luau
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from luau_exec import execute_luau  # noqa: E402


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path,
                        default=REPO_ROOT / "data" / "luau-tasks" / "train.jsonl")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--luau-bin", default="luau")
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = {str(row["id"]): row for row in iter_jsonl(args.tasks)}
    samples = list(iter_jsonl(args.samples))
    if args.limit:
        samples = samples[: args.limit]

    kept = 0
    total = 0
    per_family: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for sample in samples:
            row = rows.get(str(sample.get("id", "")))
            if row is None:
                continue
            total += 1
            family = str(sample.get("family", row.get("family", "unknown")))
            result = execute_luau(
                str(sample.get("text", "")),
                row.get("harness", {}),
                args.luau_bin,
                timeout=args.timeout,
            )
            item = per_family[family]
            item[0] += 1
            if result.ok:
                kept += 1
                item[1] += 1
                handle.write(json.dumps({
                    "id": sample.get("id"),
                    "family": family,
                    "instruction": sample.get("instruction", row.get("instruction")),
                    "text": sample.get("text", ""),
                    "source": "teacher",
                }, ensure_ascii=False) + "\n")
    print(f"kept {kept}/{total} = {kept/max(total,1):.1%} -> {args.out}")
    for family in sorted(per_family):
        count, ok = per_family[family]
        print(f"  {family:32s} {ok:3d}/{count:3d} = {ok/max(count,1):.0%}")


if __name__ == "__main__":
    main()
