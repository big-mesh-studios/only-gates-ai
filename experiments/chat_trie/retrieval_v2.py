#!/usr/bin/env python3
"""Chat Tree retrieval v2: fields, stemming, symmetric lexical, abstention.

Stage 1 of `GENERALIZATION_PLAN.md`:

* index prompt + answer as separate fields (answer weight configurable),
* optional Snowball stemming,
* Dice / query-normalized lexical scoring,
* centered 256-bit Word2Bits semantic score,
* a risk-coverage threshold sweep for abstention.

    python3 experiments/chat_trie/retrieval_v2.py \
      --data-dir experiments/chat_trie/data/bench/paraphrase \
      --eval experiments/chat_trie/data/bench/paraphrase/eval.jsonl \
      --stem --fields prompt,answer --out /tmp/paraphrase-v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import snowballstemmer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from source_router import group_for  # noqa: E402
from spike_sa import content_terms  # noqa: E402
from tokenize_sample import iter_jsonl  # noqa: E402
from word2bits import load_asset  # noqa: E402

BITS = 256


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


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


def weighted_signature(
    term_weights: Mapping[str, int],
    vectors: Mapping[str, int],
    bits: int = BITS,
) -> int:
    sums = [0] * bits
    known = 0
    for term, weight in term_weights.items():
        value = vectors.get(term)
        if value is None:
            continue
        known += weight
        for bit in range(bits):
            sums[bit] += weight if (value >> bit) & 1 else -weight
    if known == 0:
        return 0
    signature = 0
    for bit in range(bits):
        if sums[bit] >= 0:
            signature |= 1 << bit
    return signature


def signature_similarity(left: int, right: int, bits: int = BITS) -> int:
    if not left or not right:
        return 0
    return (bits - (left ^ right).bit_count()) * 1000 // bits


class RetrievalIndexV2:
    def __init__(
        self,
        docs: Sequence[Mapping],
        vectors: Mapping[str, int],
        *,
        use_answer: bool = True,
        answer_weight: float = 0.4,
        stem: bool = False,
        lexical: str = "dice",
        semantic_mode: str = "pooled",
        semantic_weight: int = 400,
        semantic_center: bool = True,
        group_bonus: int = 0,
    ) -> None:
        self.docs = list(docs)
        self.vectors = vectors
        self.use_answer = use_answer
        self.answer_weight = answer_weight
        self.lexical_mode = lexical
        self.semantic_mode = semantic_mode
        self.semantic_weight = semantic_weight
        self.semantic_center = semantic_center
        self.group_bonus = group_bonus
        self.stemmer = snowballstemmer.stemmer("english") if stem else None
        self.stem_enabled = stem

        self.prompt_terms: List[Set[str]] = []
        self.answer_terms: List[Set[str]] = []
        self.prompt_orig: List[Set[str]] = []
        self.answer_orig: List[Set[str]] = []
        self.semantic: List[int] = []
        self.doc_vectors: List[List[int]] = []
        self.groups: List[str] = []

        prompt_df: Counter = Counter()
        answer_df: Counter = Counter()
        all_df: Counter = Counter()
        for doc in self.docs:
            prompt = str(doc.get("prompt_text", ""))
            prompt_orig = set(content_terms(prompt))
            prompt_stem = self.stem_terms(prompt_orig)
            if self.use_answer:
                answer = str(doc.get("response_text", ""))
                answer_orig = set(content_terms(answer))
                answer_stem = self.stem_terms(answer_orig)
            else:
                answer_orig = set()
                answer_stem = set()
            self.prompt_orig.append(prompt_orig)
            self.answer_orig.append(answer_orig)
            self.prompt_terms.append(prompt_stem)
            self.answer_terms.append(answer_stem)
            prompt_df.update(prompt_stem)
            if self.use_answer:
                answer_df.update(answer_stem)
                all_df.update(prompt_stem | answer_stem)
            else:
                all_df.update(prompt_stem)
            self.groups.append(str(doc.get("group", "other")))

        self.idf_prompt = self._idf(prompt_df, len(self.docs))
        self.idf_answer = self._idf(answer_df, len(self.docs))
        self.idf_all = self._idf(all_df, len(self.docs))
        self.unseen_idf = max(1, int(1000 * math.log(len(self.docs) + 1)))

        self.prompt_idf_sum = [
            sum(self.idf_prompt.get(term, self.unseen_idf) for term in terms)
            for terms in self.prompt_terms
        ]
        self.answer_idf_sum = [
            sum(self.idf_answer.get(term, self.unseen_idf) for term in terms)
            for terms in self.answer_terms
        ]

        for index in range(len(self.docs)):
            weights: Dict[str, int] = {}
            for term in self.prompt_orig[index]:
                weights[term] = weights.get(term, 0) + self.idf_all.get(
                    term, self.unseen_idf
                )
            if self.use_answer:
                answer_boost = max(1, int(round(1000 * self.answer_weight)))
                for term in self.answer_orig[index]:
                    weights[term] = weights.get(term, 0) + (
                        self.idf_all.get(term, self.unseen_idf) * answer_boost // 1000
                    )
            self.semantic.append(weighted_signature(weights, self.vectors))
            if self.semantic_mode == "maxsim":
                term_vectors = {
                    self.vectors[term]
                    for term in weights
                    if term in self.vectors
                }
                self.doc_vectors.append(list(term_vectors))

    @staticmethod
    def _idf(document_frequency: Counter, count: int) -> Dict[str, int]:
        return {
            term: max(1, int(1000 * math.log((count + 1) / (frequency + 1))))
            for term, frequency in document_frequency.items()
        }

    def stem_terms(self, terms: Iterable[str]) -> Set[str]:
        values = list(terms)
        if self.stemmer is None:
            return set(values)
        return set(self.stemmer.stemWords(values))

    def search(self, query: str, top_k: int = 5) -> Dict:
        query_orig = set(content_terms(query))
        query_terms = self.stem_terms(query_orig)
        query_idf_prompt = sum(
            self.idf_prompt.get(term, self.unseen_idf) for term in query_terms
        )
        query_idf_answer = (
            sum(self.idf_answer.get(term, self.unseen_idf) for term in query_terms)
            if self.use_answer
            else 0
        )
        query_weights = {
            term: self.idf_all.get(term, self.unseen_idf) for term in query_orig
        }
        query_semantic = (
            weighted_signature(query_weights, self.vectors)
            if self.semantic_mode == "pooled"
            else 0
        )
        query_coverage = (
            sum(1 for term in query_orig if term in self.idf_all) / len(query_orig)
            if query_orig
            else 0.0
        )

        scored: List[Dict] = []
        for index, doc in enumerate(self.docs):
            shared_prompt = query_terms & self.prompt_terms[index]
            shared_answer = (
                query_terms & self.answer_terms[index] if self.use_answer else set()
            )
            prompt_score = self._lexical(
                shared_prompt,
                query_idf_prompt,
                self.prompt_idf_sum[index],
                self.idf_prompt,
            )
            answer_score = self._lexical(
                shared_answer,
                query_idf_answer,
                self.answer_idf_sum[index],
                self.idf_answer,
            )
            if self.use_answer and self.answer_weight > 0:
                lexical = int(
                    round(
                        (prompt_score + self.answer_weight * answer_score)
                        / (1.0 + self.answer_weight)
                    )
                )
            else:
                lexical = prompt_score

            if self.semantic_mode == "maxsim":
                semantic = self._maxsim(query_orig, query_weights, index)
            else:
                raw_semantic = signature_similarity(
                    query_semantic, self.semantic[index]
                )
                semantic = raw_semantic
                if self.semantic_center:
                    semantic = max(0, min(1000, (raw_semantic - 500) * 2))
            if lexical == 0 and semantic == 0:
                continue

            combined = (
                lexical * (1000 - self.semantic_weight)
                + semantic * self.semantic_weight
            ) // 1000
            scored.append({
                "index": index,
                "doc": doc,
                "score": combined,
                "lexical": lexical,
                "semantic": semantic,
            })

        scored.sort(key=lambda item: (-item["score"], item["index"]))
        tally: Counter = Counter()
        for branch in scored[:24]:
            tally[str(branch["doc"].get("group", "other"))] += branch["score"]
        predicted = tally.most_common(1)[0][0] if tally else "other"
        if self.group_bonus:
            for branch in scored:
                if branch["doc"].get("group") == predicted:
                    branch["score"] += self.group_bonus
            scored.sort(key=lambda item: (-item["score"], item["index"]))
        branches = scored[:top_k]
        top = branches[0] if branches else None
        margin = (top["score"] - branches[1]["score"]) if len(branches) > 1 else 0
        confidence = 0.0
        if top:
            base = (top["score"] - 250) / 600 + min(120, margin) / 2000
            gate = 0.55 + 0.45 * clamp01(top["semantic"] / 1000)
            confidence = clamp01(base * gate)
        return {
            "branches": branches,
            "predicted_group": predicted,
            "confidence": confidence,
            "coverage": query_coverage,
            "query_terms": len(query_orig),
        }

    def _maxsim(
        self,
        query_orig: Set[str],
        query_weights: Mapping[str, int],
        doc_index: int,
    ) -> int:
        """Token-level binary late interaction: each query token matches its
        best document token. Still XOR + popcount, no matmul."""
        doc_vectors = self.doc_vectors[doc_index]
        if not doc_vectors:
            return 0
        total = 0
        denominator = 0
        for term in query_orig:
            query_vector = self.vectors.get(term)
            if query_vector is None:
                continue
            weight = query_weights.get(term, 1)
            best = 0
            for doc_vector in doc_vectors:
                similarity = (
                    BITS - (query_vector ^ doc_vector).bit_count()
                ) * 1000 // BITS
                if similarity > best:
                    best = similarity
            total += weight * best
            denominator += weight
        if denominator == 0:
            return 0
        raw = total // denominator
        if self.semantic_center:
            return max(0, min(1000, (raw - 500) * 2))
        return raw

    def _lexical(
        self,
        shared: Set[str],
        query_idf: int,
        doc_idf: int,
        idf: Mapping[str, int],
    ) -> int:
        if not shared:
            return 0
        shared_idf = sum(idf.get(term, self.unseen_idf) for term in shared)
        if self.lexical_mode == "qnorm":
            return max(1, shared_idf * 1000 // (query_idf + 1))
        # Dice: symmetric, so a long document cannot win on one shared term.
        return max(1, 2 * shared_idf * 1000 // (query_idf + doc_idf + 1))

def semantic_answer_similarity(
    reference: str, candidate: str, vectors: Mapping[str, int]
) -> int:
    left = weighted_signature(
        {term: 1000 for term in set(content_terms(reference))}, vectors
    )
    right = weighted_signature(
        {term: 1000 for term in set(content_terms(candidate))}, vectors
    )
    return signature_similarity(left, right)


def load_docs(data_dir: Path) -> List[Dict]:
    docs = list(iter_jsonl(data_dir / "pairs.jsonl"))
    for doc in docs:
        if not doc.get("group"):
            doc["group"] = group_for(
                str(doc.get("source", "unknown")),
                str(doc.get("prompt_text", "")),
            )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--word2bits-dir", type=Path,
                        default=SCRIPT_DIR / "data" / "word2bits" / "400k-256")
    parser.add_argument("--fields", default="prompt,answer")
    parser.add_argument("--answer-weight", type=float, default=0.4)
    parser.add_argument("--stem", action="store_true")
    parser.add_argument("--lexical", choices=["dice", "qnorm"], default="dice")
    parser.add_argument("--semantic-mode", choices=["pooled", "maxsim"],
                        default="pooled")
    parser.add_argument("--semantic-weight", type=int, default=400)
    parser.add_argument("--no-semantic-center", action="store_true")
    parser.add_argument("--group-bonus", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    use_answer = "answer" in {part.strip() for part in args.fields.split(",")}
    docs = load_docs(args.data_dir)
    _, vectors, bits = load_asset(args.word2bits_dir)
    if bits != BITS:
        raise SystemExit(f"expected {BITS}-bit vectors, got {bits}")
    eval_rows = list(iter_jsonl(args.eval))
    if args.limit > 0:
        eval_rows = eval_rows[: args.limit]

    index = RetrievalIndexV2(
        docs,
        vectors,
        use_answer=use_answer,
        answer_weight=args.answer_weight,
        stem=args.stem,
        lexical=args.lexical,
        semantic_mode=args.semantic_mode,
        semantic_weight=args.semantic_weight,
        semantic_center=not args.no_semantic_center,
        group_bonus=args.group_bonus,
    )
    print(
        f"docs={len(docs):,} eval={len(eval_rows):,} "
        f"fields={'prompt+answer' if use_answer else 'prompt'} "
        f"stem={args.stem} lexical={args.lexical} "
        f"semantic={args.semantic_mode} "
        f"semantic_weight={args.semantic_weight} "
        f"center={not args.no_semantic_center}"
    )

    results: List[Dict] = []
    id_hits = 0
    group_hits = 0
    mrr_total = 0.0
    f1_total = 0.0
    semantic_total = 0.0
    coverage_total = 0.0
    confidence_total = 0.0
    for number, row in enumerate(eval_rows, 1):
        prompt = str(row.get("prompt_text", "")).strip()
        if not prompt:
            continue
        result = index.search(prompt, top_k=args.top_k)
        branches = result["branches"]
        top = branches[0] if branches else None
        reference_id = str(row.get("reference_id", ""))
        reference_answer = str(row.get("response_text", ""))
        true_group = str(row.get("group", ""))
        id_hit = bool(top and reference_id and str(top["doc"].get("id")) == reference_id)
        group_hit = bool(top and true_group and top["doc"].get("group") == true_group)
        rank = 0
        for position, branch in enumerate(branches, 1):
            if reference_id and str(branch["doc"].get("id")) == reference_id:
                rank = position
                break
        mrr = 1.0 / rank if rank else 0.0
        f1 = token_f1(reference_answer, str(top["doc"].get("response_text", ""))) if top else 0.0
        semantic = (
            semantic_answer_similarity(
                reference_answer, str(top["doc"].get("response_text", "")), vectors
            )
            if top
            else 0
        )
        id_hits += int(id_hit)
        group_hits += int(group_hit)
        mrr_total += mrr
        f1_total += f1
        semantic_total += semantic
        coverage_total += result["coverage"]
        confidence_total += result["confidence"]
        record = {
            "prompt": prompt,
            "reference": reference_answer,
            "reference_id": reference_id,
            "true_group": true_group,
            "predicted_group": result["predicted_group"],
            "confidence": result["confidence"],
            "coverage": result["coverage"],
            "id_hit": id_hit,
            "group_hit": group_hit,
            "mrr": mrr,
            "f1": f1,
            "answer_semantic": semantic,
            "branches": [
                {
                    "id": branch["doc"].get("id"),
                    "prompt": branch["doc"].get("prompt_text"),
                    "answer": branch["doc"].get("response_text"),
                    "group": branch["doc"].get("group"),
                    "origin": branch["doc"].get("origin", "base"),
                    "score": branch["score"],
                    "lexical": branch["lexical"],
                    "semantic": branch["semantic"],
                }
                for branch in branches
            ],
        }
        results.append(record)
        if number <= args.examples:
            print("\n" + "=" * 78)
            print(f"[{number}] confidence={result['confidence']:.2f} "
                  f"coverage={result['coverage']:.2f} group={true_group}")
            print("PROMPT   :", prompt[:240].replace("\n", " "))
            print("REFERENCE:", reference_answer[:240].replace("\n", " "))
            if top:
                print(
                    f"TOP      score={top['score']} lex={top['lexical']} "
                    f"sem={top['semantic']} id={top['doc'].get('id')}"
                )
                print("MATCH    :", str(top["doc"].get("prompt_text", ""))[:200].replace("\n", " "))
                print("ANSWER   :", str(top["doc"].get("response_text", ""))[:300].replace("\n", " "))

    count = max(1, len(results))
    print("\n" + "-" * 78)
    print(
        f"top1-id={id_hits/count:.1%} top1-group={group_hits/count:.1%} "
        f"MRR@5={mrr_total/count:.3f} F1={f1_total/count:.3f} "
        f"answer-sem={semantic_total/count:.1f} "
        f"coverage={coverage_total/count:.1%} "
        f"mean-conf={confidence_total/count:.2f}"
    )

    # Risk-coverage sweep. For paraphrase eval the signal is top-1 id; for the
    # unseen eval, F1 is the best cheap proxy until the Qwen judge runs.
    thresholds = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    print("\nthreshold  coverage  id-hit   group-hit  mean-F1")
    for threshold in thresholds:
        selected = [row for row in results if row["confidence"] >= threshold]
        if not selected:
            print(f"{threshold:9.1f}  {0.0:7.1%}  {0.0:7.1%}  {0.0:9.1%}  {0.0:7.3f}")
            continue
        size = len(selected)
        print(
            f"{threshold:9.1f}  {size/len(results):7.1%}  "
            f"{sum(r['id_hit'] for r in selected)/size:7.1%}  "
            f"{sum(r['group_hit'] for r in selected)/size:9.1%}  "
            f"{sum(r['f1'] for r in selected)/size:7.3f}"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for record in results:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
