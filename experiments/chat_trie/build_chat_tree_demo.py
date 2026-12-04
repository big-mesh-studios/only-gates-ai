#!/usr/bin/env python3
"""Build the compact Chat Tree retrieval asset for the web demo.

The asset is the Qwen-distilled teacher corpus only: each original prompt and
each self-contained paraphrase becomes one retrieval document. Answers are
shared by the two surface forms.

Outputs (all under the app's public models directory):

* ``manifest.json`` — counts, integer IDF table, stopwords, scoring knobs.
* ``docs.json`` — prompt, answer, group, origin, term ids, 256-bit signature.
* ``vocab.txt`` — one word per line.
* ``vectors.bin`` — 32-byte little-endian 256-bit Word2Bits signs per word.

    python3 experiments/chat_trie/build_chat_tree_demo.py
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_router import group_for  # noqa: E402
from spike_sa import STOPWORDS, content_terms, semantic_signature  # noqa: E402
from word2bits import load_asset  # noqa: E402


def normalize_prompt(text: str) -> str:
    return " ".join(str(text).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", nargs="+", default=None,
                        help="teacher JSONL files (default: data/teacher-pairs-*.jsonl)")
    parser.add_argument("--word2bits-dir", type=Path,
                        default=HERE / "data" / "word2bits" / "400k-256")
    parser.add_argument("--out", type=Path,
                        default=HERE.parent.parent / "apps" / "only-gates-ai"
                        / "public" / "models" / "chat-tree")
    parser.add_argument("--base-pairs", type=Path, default=None,
                        help="optional OpenHermes pairs.jsonl to add as base docs")
    parser.add_argument("--base-limit", type=int, default=0)
    parser.add_argument("--vocab", type=int, default=30000)
    parser.add_argument("--semantic-weight", type=int, default=400)
    parser.add_argument("--group-bonus", type=int, default=0)
    parser.add_argument("--abstain-threshold", type=float, default=0.45)
    args = parser.parse_args()

    paths = args.teacher or sorted(glob.glob(str(HERE / "data" / "teacher-pairs-*.jsonl")))
    if not paths:
        raise SystemExit("no teacher files found")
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
    print(f"teacher rows: {len(rows):,} from {len(paths)} files")

    docs: List[Dict] = []
    seen_prompts = set()
    for row in rows.values():
        prompt = str(row["prompt_text"]).strip()
        answer = str(row["answer"]).strip()
        if not prompt or not answer:
            continue
        seen_prompts.add(normalize_prompt(prompt))
        docs.append({
            "id": row.get("id"),
            "group": row.get("group", "other"),
            "source": row.get("source", "unknown"),
            "origin": "prompt",
            "prompt": prompt,
            "answer": answer,
        })
        paraphrase = str(row.get("paraphrase", "")).strip()
        if paraphrase:
            seen_prompts.add(normalize_prompt(paraphrase))
            docs.append({
                "id": row.get("id"),
                "group": row.get("group", "other"),
                "source": row.get("source", "unknown"),
                "origin": "paraphrase",
                "prompt": paraphrase,
                "answer": answer,
            })
    teacher_docs = len(docs)
    print(f"teacher documents: {teacher_docs:,} (prompts + paraphrases)")

    if args.base_pairs is not None:
        added = 0
        with args.base_pairs.open("r", encoding="utf-8") as handle:
            for line in handle:
                if args.base_limit and added >= args.base_limit:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = str(row.get("prompt_text", "")).strip()
                answer = str(row.get("response_text", "")).strip()
                key = normalize_prompt(prompt)
                if not prompt or not answer or key in seen_prompts:
                    continue
                if not (20 <= len(prompt) <= 2000):
                    continue
                seen_prompts.add(key)
                source = str(row.get("source", "unknown"))
                docs.append({
                    "id": row.get("id") or f"base-{added}",
                    "group": group_for(source, prompt),
                    "source": source,
                    "origin": "base",
                    "prompt": prompt,
                    "answer": answer,
                })
                added += 1
        print(f"base documents: {added:,}")

    print(f"documents: {len(docs):,} total")

    document_terms = [set(content_terms(doc["prompt"])) for doc in docs]
    frequency: Counter = Counter()
    for terms in document_terms:
        frequency.update(terms)
    document_frequency: Counter = Counter()
    for terms in document_terms:
        document_frequency.update(terms)
    idf = {
        term: max(1, int(1000 * math.log((len(docs) + 1) / (count + 1))))
        for term, count in document_frequency.items()
    }

    _, vectors, bits = load_asset(args.word2bits_dir)
    if bits != 256:
        raise SystemExit(f"expected 256-bit vectors, got {bits}")
    candidates = [
        (term, count) for term, count in frequency.items()
        if term in vectors and term not in STOPWORDS
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    vocab = [term for term, _ in candidates[: args.vocab]]
    term_index = {term: index for index, term in enumerate(vocab)}
    print(f"vocab: {len(vocab):,} words (dataset terms in Word2Bits: {len(candidates):,})")

    packed = bytearray()
    for term in vocab:
        packed += int(vectors[term]).to_bytes(32, "little")

    out_docs = []
    for doc, terms in zip(docs, document_terms):
        ids = sorted({term_index[t] for t in terms if t in term_index})
        signature = semantic_signature(doc["prompt"], idf, vectors, 256)
        out_docs.append({
            "id": doc["id"],
            "g": doc["group"],
            "o": doc["origin"],
            "p": doc["prompt"],
            "a": doc["answer"],
            "t": ids,
            "s": f"{signature:064x}",
        })

    groups = Counter(doc["g"] for doc in out_docs)
    manifest = {
        "format": "chat-tree-retrieval",
        "version": 1,
        "created": date.today().isoformat(),
        "model": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 + OpenHermes 2.5",
        "docs": len(out_docs),
        "teacherDocs": teacher_docs,
        "baseDocs": len(out_docs) - teacher_docs,
        "vocab": len(vocab),
        "bits": bits,
        "abstainThreshold": args.abstain_threshold,
        "groups": dict(sorted(groups.items())),
        "stopwords": sorted(STOPWORDS),
        "idf": [idf.get(term, 1) for term in vocab],
        "semanticWeight": args.semantic_weight,
        "groupBonus": args.group_bonus,
        "groupCount": 3,
        "topK": 5,
        "paraphraseTop1": 0.903,
        "retrievalEval": {
            "unseenF1": 0.091,
            "unseenF1AtConfidence04": 0.377,
            "coverageAtConfidence04": 0.10,
        },
        "notes": (
            "Retrieval over 10k OpenHermes pairs plus a Qwen2.5-7B-distilled "
            "teacher corpus. No transformer runs in the browser."
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "docs.json").write_text(
        json.dumps(out_docs, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (args.out / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (args.out / "vectors.bin").write_bytes(bytes(packed))

    total = 0
    for name in ("manifest.json", "docs.json", "vocab.txt", "vectors.bin"):
        size = (args.out / name).stat().st_size
        total += size
        print(f"  {name:14s} {size/1024/1024:7.2f} MB")
    print(f"  {'total':14s} {total/1024/1024:7.2f} MB -> {args.out}")


if __name__ == "__main__":
    main()
