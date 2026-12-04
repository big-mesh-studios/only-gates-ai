#!/usr/bin/env python3
"""Merge teacher answer/paraphrase pairs into a retrieval corpus.

For every teacher row we emit two retrieval documents:

* the original prompt paired with the teacher answer (replacing the base pair
  with the same prompt, so the exact match returns the teacher answer), and
* the teacher paraphrase paired with the same answer (new surface form).

The held-out ``eval.jsonl`` and ``vocab.json`` are copied unchanged, so the
same 500 eval conversations can be used before and after.

    python3 experiments/chat_trie/merge_teacher_pairs.py \
      --base-dir experiments/chat_trie/data/80k \
      --teacher experiments/chat_trie/data/teacher-pairs-0.jsonl \
      --out-dir experiments/chat_trie/data/80k-teacher
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenize_sample import iter_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path,
                        default=HERE / "data" / "80k")
    parser.add_argument("--teacher", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path,
                        default=HERE / "data" / "80k-teacher")
    args = parser.parse_args()

    teacher: Dict[str, Dict] = {}
    for path in args.teacher:
        for row in iter_jsonl(path):
            answer = str(row.get("answer", "")).strip()
            prompt = str(row.get("prompt_text", "")).strip()
            if not prompt or not answer:
                continue
            teacher[prompt] = row
    if not teacher:
        raise SystemExit("no usable teacher rows")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("eval.jsonl", "vocab.json"):
        shutil.copy2(args.base_dir / name, args.out_dir / name)

    replaced = 0
    base_written = 0
    with (args.out_dir / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in iter_jsonl(args.base_dir / "pairs.jsonl"):
            prompt = str(pair.get("prompt_text", "")).strip()
            if prompt in teacher:
                row = teacher[prompt]
                record = {
                    "id": pair.get("id") or row.get("id"),
                    "source": pair.get("source", row.get("source", "unknown")),
                    "group": row.get("group", "other"),
                    "origin": "teacher",
                    "prompt_text": prompt,
                    "response_text": str(row["answer"]).strip(),
                }
                replaced += 1
            else:
                record = pair
                if not record.get("origin"):
                    record["origin"] = "base"
                base_written += 1
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        paraphrase_written = 0
        paraphrase_skipped = 0
        for prompt, row in teacher.items():
            paraphrase = str(row.get("paraphrase", "")).strip()
            if not paraphrase:
                paraphrase_skipped += 1
                continue
            record = {
                "id": f"{row.get('id', 'teacher')}-paraphrase",
                "source": row.get("source", "unknown"),
                "group": row.get("group", "other"),
                "origin": "teacher-paraphrase",
                "prompt_text": paraphrase,
                "response_text": str(row["answer"]).strip(),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            paraphrase_written += 1

    print(
        f"base kept={base_written:,} replaced={replaced:,} "
        f"paraphrases={paraphrase_written:,} "
        f"paraphrases_skipped={paraphrase_skipped:,} total="
        f"{base_written + replaced + paraphrase_written:,}"
    )
    print(f"wrote {args.out_dir / 'pairs.jsonl'}")


if __name__ == "__main__":
    main()
