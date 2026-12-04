#!/usr/bin/env python3
"""Build frozen generalization splits for the Chat Tree retrieval work.

Outputs:

* ``data/bench/unseen/pairs.jsonl`` — 80% of teacher prompts + paraphrases.
* ``data/bench/unseen/eval.jsonl`` — 20% held-out original prompts.
* ``data/bench/paraphrase/pairs.jsonl`` — all 1,200 original prompts only.
* ``data/bench/paraphrase/eval.jsonl`` — 1,173 held-out paraphrases.
* ``data/bench/ood-eval.jsonl`` — the 500 OpenHermes eval conversations.
* ``data/bench/manifest.json`` — counts and split rules.

The unseen split holds out whole prompt ids, so the query prompt and all of its
paraphrases are absent from the index.

    python3 experiments/chat_trie/make_generalization_splits.py
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from datetime import date
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load_teacher(paths: List[str]) -> Dict[str, Dict]:
    rows: Dict[str, Dict] = {}
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if str(row.get("answer", "")).strip():
                    rows[str(row.get("id"))] = row
    return rows


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", nargs="+", default=None)
    parser.add_argument("--eval-dir", type=Path, default=DATA / "80k")
    parser.add_argument("--out-dir", type=Path, default=DATA / "bench")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-fraction", type=float, default=0.2)
    args = parser.parse_args()

    paths = args.teacher or sorted(glob.glob(str(DATA / "teacher-pairs-*.jsonl")))
    if not paths:
        raise SystemExit("no teacher files found")
    teacher = load_teacher(paths)
    if len(teacher) < 10:
        raise SystemExit(f"only {len(teacher)} teacher rows")

    ids = sorted(teacher)
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    eval_count = max(1, int(round(len(ids) * args.eval_fraction)))
    eval_ids = set(ids[:eval_count])
    index_ids = set(ids) - eval_ids
    print(f"teacher rows={len(ids):,} index={len(index_ids):,} eval={len(eval_ids):,}")

    # Unseen-prompt split: index prompts + paraphrases from the 80%, query
    # originals from the held-out 20%.
    unseen_docs: List[Dict] = []
    for row_id in sorted(index_ids):
        row = teacher[row_id]
        base = {
            "id": row_id,
            "group": row.get("group", "other"),
            "source": row.get("source", "unknown"),
            "response_text": str(row["answer"]).strip(),
        }
        unseen_docs.append({
            **base,
            "origin": "prompt",
            "prompt_text": str(row["prompt_text"]).strip(),
        })
        paraphrase = str(row.get("paraphrase", "")).strip()
        if paraphrase:
            unseen_docs.append({
                **base,
                "origin": "paraphrase",
                "prompt_text": paraphrase,
            })

    unseen_eval = []
    for row_id in sorted(eval_ids):
        row = teacher[row_id]
        unseen_eval.append({
            "id": row_id,
            "group": row.get("group", "other"),
            "source": row.get("source", "unknown"),
            "prompt_text": str(row["prompt_text"]).strip(),
            "response_text": str(row["answer"]).strip(),
            "reference_id": row_id,
            "reference_prompt": str(row["prompt_text"]).strip(),
        })

    # Paraphrase holdout: index every original prompt, query every paraphrase.
    paraphrase_docs = [
        {
            "id": row_id,
            "group": row.get("group", "other"),
            "source": row.get("source", "unknown"),
            "origin": "prompt",
            "prompt_text": str(row["prompt_text"]).strip(),
            "response_text": str(row["answer"]).strip(),
        }
        for row_id, row in teacher.items()
    ]
    paraphrase_eval = [
        {
            "id": row_id,
            "group": row.get("group", "other"),
            "source": row.get("source", "unknown"),
            "prompt_text": str(row["paraphrase"]).strip(),
            "response_text": str(row["answer"]).strip(),
            "reference_id": row_id,
            "reference_prompt": str(row["prompt_text"]).strip(),
        }
        for row_id, row in teacher.items()
        if str(row.get("paraphrase", "")).strip()
    ]

    # OOD eval: keep the 500 held-out OpenHermes conversations untouched.
    ood_path = args.eval_dir / "eval.jsonl"
    ood_eval = []
    with ood_path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ood_eval.append({
                "id": row.get("id") or f"ood-{number}",
                "group": "unknown",
                "source": row.get("source", "unknown"),
                "prompt_text": row["prompt_text"],
                "response_text": row["response_text"],
                "reference_id": row.get("id") or f"ood-{number}",
                "reference_prompt": row["prompt_text"],
            })

    out = args.out_dir
    write_jsonl(out / "unseen" / "pairs.jsonl", unseen_docs)
    write_jsonl(out / "unseen" / "eval.jsonl", unseen_eval)
    write_jsonl(out / "paraphrase" / "pairs.jsonl", paraphrase_docs)
    write_jsonl(out / "paraphrase" / "eval.jsonl", paraphrase_eval)
    write_jsonl(out / "ood-eval.jsonl", ood_eval)

    index_prompts = {doc["id"] for doc in unseen_docs}
    overlap = eval_ids & index_prompts
    if overlap:
        raise SystemExit(f"leakage: {len(overlap)} held-out ids in the index")

    manifest = {
        "created": date.today().isoformat(),
        "seed": args.seed,
        "eval_fraction": args.eval_fraction,
        "teacher_rows": len(ids),
        "unseen_index_ids": len(index_ids),
        "unseen_eval_ids": len(eval_ids),
        "unseen_docs": len(unseen_docs),
        "paraphrase_docs": len(paraphrase_docs),
        "paraphrase_eval": len(paraphrase_eval),
        "ood_eval": len(ood_eval),
        "split_rule": (
            "Shuffle prompt ids with the seed; the first eval_fraction are held "
            "out. The unseen index contains only the remaining ids, with both "
            "their original prompts and paraphrases."
        ),
        "files": {
            "unseen_pairs": "unseen/pairs.jsonl",
            "unseen_eval": "unseen/eval.jsonl",
            "paraphrase_pairs": "paraphrase/pairs.jsonl",
            "paraphrase_eval": "paraphrase/eval.jsonl",
            "ood_eval": "ood-eval.jsonl",
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
