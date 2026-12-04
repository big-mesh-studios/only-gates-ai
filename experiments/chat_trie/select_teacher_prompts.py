#!/usr/bin/env python3
"""Select a stratified teacher prompt set from the 80k OpenHermes pairs.

The retrieval router is weakest on factual/general/other, so the quotas lean
there. The output is one JSONL row per prompt with its group and source.

    python3 experiments/chat_trie/select_teacher_prompts.py --rows 1200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_router import group_for  # noqa: E402
from tokenize_sample import iter_jsonl  # noqa: E402

def normalize_prompt(text: str) -> str:
    """Whitespace-insensitive key for exclusion/leak checks."""
    return " ".join(str(text).split())


DEFAULT_QUOTAS = {
    "factual": 350,
    "general": 350,
    "other": 250,
    "code": 120,
    "math": 80,
    "writing": 50,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path,
                        default=HERE / "data" / "80k" / "pairs.jsonl")
    parser.add_argument("--out", type=Path,
                        default=HERE / "data" / "teacher-prompts.jsonl")
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--exclude", type=Path, nargs="+", default=[],
                        help="JSONL files whose prompt_text should be skipped")
    parser.add_argument("--exclude-eval", type=Path, default=None,
                        help="eval JSONL whose prompt_text should be skipped")
    args = parser.parse_args()

    excluded = set()
    for path in args.exclude:
        for row in iter_jsonl(path):
            text = normalize_prompt(row.get("prompt_text", ""))
            if text:
                excluded.add(text)
    if args.exclude_eval is not None:
        for row in iter_jsonl(args.exclude_eval):
            text = normalize_prompt(row.get("prompt_text", ""))
            if text:
                excluded.add(text)
    print(f"excluding {len(excluded):,} prompt texts")

    quotas = dict(DEFAULT_QUOTAS)
    scale = args.rows / sum(quotas.values())
    quotas = {group: max(5, int(round(count * scale))) for group, count in quotas.items()}

    by_group: Dict[str, List[Dict]] = defaultdict(list)
    seen = set()
    for pair in iter_jsonl(args.pairs):
        text = pair.get("prompt_text", "").strip()
        key = normalize_prompt(text)
        if not (20 <= len(text) <= 1500) or key in seen or key in excluded:
            continue
        seen.add(key)
        group = group_for(pair.get("source", "unknown"), text)
        by_group[group].append({
            "id": pair.get("id") or f"{group}-{len(by_group[group])}",
            "source": pair.get("source", "unknown"),
            "group": group,
            "prompt_text": text,
        })

    rng = random.Random(args.seed)
    selected: List[Dict] = []
    for group, quota in quotas.items():
        candidates = by_group.get(group, [])
        rng.shuffle(candidates)
        selected.extend(candidates[:quota])
        print(f"{group:10s} {min(quota, len(candidates)):4d}/{quota:4d} "
              f"(pool {len(candidates):,})")
    rng.shuffle(selected)
    selected = selected[: args.rows]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    chars = sum(len(row["prompt_text"]) for row in selected)
    print(f"wrote {len(selected):,} prompts, {chars:,} chars -> {args.out}")


if __name__ == "__main__":
    main()
