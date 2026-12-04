#!/usr/bin/env python3
"""Source-routed retrieval + reranker for the chat-trie spike.

Grouping is learned from prompt content (with OpenHermes source metadata as a
fallback). Retrieval searches the predicted group(s), scores lexical overlap
and Word2Bits semantic similarity, and adds a source-group prior.

    python3 experiments/chat_trie/retrieval.py --data-dir experiments/chat_trie/data \
      --prompts 20 --top-k 5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from source_router import SourceRouter, group_for, group_rows  # noqa: E402
from spike_sa import content_terms, load_word2bits, semantic_signature  # noqa: E402
from tokenize_sample import detokenize, iter_jsonl  # noqa: E402
from word2bits import load_asset  # noqa: E402


def token_f1(reference: str, candidate: str) -> float:
    ref = set(content_terms(reference))
    cand = set(content_terms(candidate))
    if not ref or not cand:
        return 0.0
    overlap = len(ref & cand)
    precision = overlap / len(cand)
    recall = overlap / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


class RetrievalIndex:
    def __init__(
        self,
        pairs: Sequence[Mapping],
        vocab: Sequence[str],
        vectors: Mapping[str, int],
        bits: int = 64,
    ):
        self.pairs = pairs
        self.vocab = vocab
        self.vectors = vectors
        self.bits = bits
        grouped = group_rows(pairs)
        self.groups = [row["group"] for row in grouped]
        self.router = SourceRouter().fit(grouped)
        self.terms = [set(content_terms(pair["prompt_text"])) for pair in pairs]
        self.document_frequency: Dict[str, int] = {}
        for terms in self.terms:
            for term in terms:
                self.document_frequency[term] = self.document_frequency.get(term, 0) + 1
        self.idf = {
            term: max(1, int(1000 * math.log((len(pairs) + 1) / (count + 1))))
            for term, count in self.document_frequency.items()
        }
        self.semantic = [
            semantic_signature(pair["prompt_text"], self.idf, vectors, bits)
            for pair in pairs
        ]
        self.group_index: Dict[str, List[int]] = defaultdict(list)
        for index, group in enumerate(self.groups):
            self.group_index[group].append(index)

    def search(
        self,
        prompt: str,
        top_k: int = 5,
        group_count: int = 2,
        semantic_weight: int = 700,
        group_bonus: int = 150,
        source: str = "unknown",
    ) -> Tuple[List[Dict], str, str]:
        predicted, margin = self.router.predict(prompt)
        true_group = group_for(source, prompt)
        candidate_groups = self.router.top_groups(prompt, count=group_count)
        indices: List[int] = []
        for group in candidate_groups:
            indices.extend(self.group_index.get(group, []))
        if not indices:
            indices = list(range(len(self.pairs)))

        query_terms = set(content_terms(prompt))
        query_weight = sum(self.idf.get(term, 1) for term in query_terms)
        query_semantic = semantic_signature(
            prompt, self.idf, self.vectors, self.bits
        )
        scored: List[Dict] = []
        for index in indices:
            shared = query_terms & self.terms[index]
            lexical = 0
            if shared:
                lexical = sum(self.idf.get(term, 1) for term in shared)
                lexical = max(1, lexical * 1000 // (query_weight + 1))
            semantic = 0
            if query_semantic and self.semantic[index]:
                distance = (query_semantic ^ self.semantic[index]).bit_count()
                semantic = (64 - distance) * 1000 // 64
            if lexical == 0 and semantic == 0:
                continue
            bonus = group_bonus if self.groups[index] == predicted else 0
            combined = (
                lexical * (1000 - semantic_weight) + semantic * semantic_weight
            ) // 1000 + bonus
            scored.append({
                "index": index,
                "score": combined,
                "lexical": lexical,
                "semantic": semantic,
                "group": self.groups[index],
            })
        scored.sort(key=lambda item: (-item["score"], item["index"]))
        return scored[:top_k], predicted, true_group


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--prompts", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--semantic-weight", type=int, default=700)
    parser.add_argument("--group-bonus", type=int, default=150)
    parser.add_argument("--word2bits-dir", type=Path, default=None,
                        help="compact Word2Bits asset directory (words.json/vectors.bin)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    vocab = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    pairs = list(iter_jsonl(args.data_dir / "pairs.jsonl"))
    eval_pairs = list(iter_jsonl(args.data_dir / "eval.jsonl"))
    if args.word2bits_dir is not None:
        _, vectors, bits = load_asset(args.word2bits_dir)
        print(f"word2bits: {len(vectors):,} words, {bits} bits")
    else:
        vectors = load_word2bits(
            SCRIPT_DIR.parent.parent
            / "apps"
            / "only-gates-ai"
            / "src"
            / "assets"
            / "word-vectors.ts"
        )
        bits = 64
        print(f"word2bits: {len(vectors):,} words, 64 bits (bundled subset)")
    eval_content = {
        term for pair in eval_pairs for term in set(content_terms(pair["prompt_text"]))
    }
    known = sum(1 for term in eval_content if term in vectors)
    print(
        f"word2bits eval coverage: {known}/{len(eval_content)} = "
        f"{known/max(len(eval_content),1):.1%}"
    )
    index = RetrievalIndex(pairs, vocab, vectors, bits=bits)
    print(f"pairs={len(pairs):,} groups={dict((g, len(v)) for g, v in index.group_index.items())}")

    grouped = group_rows(pairs)
    correct, total, per_group = index.router.accuracy(grouped)
    print(f"router train accuracy={correct}/{total} = {correct/max(total,1):.1%}")
    eval_grouped = [
        {
            "prompt_text": pair["prompt_text"],
            "group": group_for(pair.get("source", "unknown"), pair["prompt_text"]),
        }
        for pair in eval_pairs
    ]
    eval_correct, eval_total, eval_per_group = index.router.accuracy(eval_grouped)
    print(
        f"router eval accuracy={eval_correct}/{eval_total} = "
        f"{eval_correct/max(eval_total,1):.1%}"
    )
    for group in sorted(eval_per_group):
        hit, count = eval_per_group[group]
        print(f"  eval {group:10s} {hit:5d}/{count:5d} = {hit/max(count,1):.1%}")

    results = []
    router_hits = 0
    group_hits = 0
    f1_total = 0.0
    for number, prompt in enumerate(eval_pairs[: args.prompts], 1):
        ranked, predicted, true_group = index.search(
            prompt["prompt_text"],
            top_k=args.top_k,
            group_count=args.groups,
            semantic_weight=args.semantic_weight,
            group_bonus=args.group_bonus,
            source=prompt.get("source", "unknown"),
        )
        if not ranked:
            continue
        nearest = ranked[0]
        pair = pairs[nearest["index"]]
        router_hits += int(predicted == true_group)
        group_hits += int(nearest["group"] == true_group)
        f1 = token_f1(prompt["response_text"], pair["response_text"])
        f1_total += f1
        record = {
            "prompt": prompt["prompt_text"],
            "reference": prompt["response_text"],
            "true_group": true_group,
            "predicted_group": predicted,
            "nearest_prompt": pair["prompt_text"],
            "nearest_response": pair["response_text"],
            "nearest_group": nearest["group"],
            "nearest_origin": pair.get("origin", "base"),
            "score": nearest["score"],
            "lexical": nearest["lexical"],
            "semantic": nearest["semantic"],
            "f1": f1,
            "top": [
                {
                    "prompt": pairs[item["index"]]["prompt_text"],
                    "response": pairs[item["index"]]["response_text"],
                    "group": item["group"],
                    "score": item["score"],
                    "lexical": item["lexical"],
                    "semantic": item["semantic"],
                }
                for item in ranked
            ],
        }
        results.append(record)
        print("\n" + "=" * 78)
        print(f"[{number}] true={true_group} predicted={predicted} top={nearest['group']}")
        print("PROMPT   :", record["prompt"][:260].replace("\n", " "))
        print("REFERENCE:", record["reference"][:260].replace("\n", " "))
        print(
            f"NEAREST  (score={nearest['score']} lex={nearest['lexical']} "
            f"sem={nearest['semantic']} f1={f1:.2f}):"
        )
        print(record["nearest_response"][:400].replace("\n", " "))

    evaluated = max(1, len(results))
    print(
        f"\nrouter group accuracy={router_hits/evaluated:.1%} "
        f"top1 true-group={group_hits/evaluated:.1%} "
        f"mean token F1={f1_total/evaluated:.3f}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for record in results:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
