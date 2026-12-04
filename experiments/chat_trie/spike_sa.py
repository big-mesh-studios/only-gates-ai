#!/usr/bin/env python3
"""Suffix-array chat spike: backoff generation, prompt retrieval, and mixture.

This is deliberately a Python reference, not the fast path. The C benchmark
measures tokens/sec; this script measures whether the idea produces anything
worth benchmarking.

    python3 experiments/chat_trie/spike_sa.py --prompts 20 --max-new 48
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from tokenize_sample import detokenize, iter_jsonl, tokenize  # noqa: E402

MAX_SCAN = 50_000
SA_SCALE = 1000

STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd she'll
she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've
were weren't what what's when when's where where's which while who who's whom
why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def content_terms(text: str) -> List[str]:
    return [
        token
        for token in tokenize(text)
        if token not in STOPWORDS
        and (any(char.isalpha() for char in token) or token.isdigit())
    ]


def load_word2bits(path: Path) -> Dict[str, int]:
    """Parse the app's 4,096-word, 64-bit Word2Bits subset."""
    text = path.read_text(encoding="utf-8")
    words_start = text.index("WORD_VECTOR_WORDS = [")
    data_start = text.index("WORD_VECTOR_DATA = [")
    words = re.findall(r'"([^"]+)"', text[words_start:data_start])
    data = re.findall(r'"([^"]+)"', text[data_start:])
    return {
        word: int.from_bytes(base64.b64decode(packed), "little")
        for word, packed in zip(words, data)
    }


def semantic_signature(
    text: str, idf: Mapping[str, int], vectors: Mapping[str, int], bits: int = 64
) -> int:
    sums = [0] * bits
    known = 0
    for term in set(content_terms(text)):
        value = vectors.get(term)
        if value is None:
            continue
        weight = idf.get(term, 1)
        known += 1
        for bit in range(bits):
            sums[bit] += weight if (value >> bit) & 1 else -weight
    if known == 0:
        return 0
    signature = 0
    for bit in range(bits):
        if sums[bit] >= 0:
            signature |= 1 << bit
    return signature


class SuffixArrayChat:
    def __init__(self, tokens: np.ndarray, sa: np.ndarray, vocab: List[str]) -> None:
        self.tokens = tokens.astype(np.int32, copy=False)
        self.sa = sa.astype(np.int32, copy=False)
        self.vocab = vocab
        self.n = len(tokens)
        self.alphabet = len(vocab)
        self.end_id = vocab.index("<|end|>")
        self.assistant_id = vocab.index("<|assistant|>")
        self.banned = {
            vocab.index(token)
            for token in ("<pad>", "<unk>", "<|doc|>", "<|system|>", "<|user|>")
            if token in vocab
        }
        counts = np.bincount(self.tokens, minlength=self.alphabet)
        self.unigram = {
            int(token): int(count)
            for token, count in enumerate(counts)
            if count > 0
        }

    def lower_bound(self, context: Sequence[int]) -> int:
        tokens = self.tokens
        sa = self.sa
        n = self.n
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            position = int(sa[mid])
            comparison = 0
            for offset, wanted in enumerate(context):
                index = position + offset
                if index >= n:
                    comparison = -1
                    break
                actual = int(tokens[index])
                if actual < wanted:
                    comparison = -1
                    break
                if actual > wanted:
                    comparison = 1
                    break
            if comparison < 0:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def range_for(self, context: Sequence[int]) -> Tuple[int, int]:
        lo = self.lower_bound(context)
        hi = self.lower_bound(list(context) + [self.alphabet + 1])
        return lo, hi

    def next_counts(self, context: Sequence[int]) -> Tuple[Dict[int, int], int, int]:
        """Return (counts, range_size, context_length)."""
        length = len(context)
        while length > 0:
            current = context[-length:]
            lo, hi = self.range_for(current)
            if hi > lo:
                total = hi - lo
                step = max(1, total // MAX_SCAN)
                counts: Dict[int, int] = {}
                usable = 0
                for index in range(lo, hi, step):
                    position = int(self.sa[index]) + length
                    if position >= self.n:
                        continue
                    token = int(self.tokens[position])
                    counts[token] = counts.get(token, 0) + step
                    usable += step
                if usable > 0:
                    return counts, total, length
            length -= 1
        return dict(self.unigram), self.n, 0

    def generate(
        self,
        context: Sequence[int],
        max_new: int,
        rng: random.Random,
        retrieval: Sequence[Tuple[int, Sequence[int]]] = (),
        retrieval_weight: int = 0,
        greedy: bool = False,
        max_context: int = 64,
    ) -> Tuple[List[int], Dict[str, float]]:
        history = list(context[-max_context:])
        output: List[int] = []
        range_sizes: List[int] = []
        matched_lengths: List[int] = []
        for step in range(max_new):
            counts, range_size, matched = self.next_counts(history)
            range_sizes.append(range_size)
            matched_lengths.append(matched)
            counts = {
                token: count
                for token, count in counts.items()
                if token not in self.banned
            }
            total = sum(counts.values())
            if total > SA_SCALE:
                counts = {
                    token: max(1, count * SA_SCALE // total)
                    for token, count in counts.items()
                }
            weights: Dict[int, int] = dict(counts)
            if retrieval_weight > 0:
                for weight, response in retrieval:
                    if step < len(response):
                        token = int(response[step])
                        if token in self.banned:
                            continue
                        weights[token] = weights.get(token, 0) + weight
            if not weights:
                break
            items = sorted(weights.items())
            total = sum(weights.values())
            if greedy:
                token = max(items, key=lambda item: (item[1], -item[0]))[0]
            else:
                draw = rng.randrange(total)
                token = items[-1][0]
                for candidate, weight in items:
                    if draw < weight:
                        token = candidate
                        break
                    draw -= weight
            if token == self.end_id:
                break
            output.append(token)
            history.append(token)
            if len(history) > max_context:
                history = history[-max_context:]
        stats = {
            "mean_range": float(np.mean(range_sizes)) if range_sizes else 0.0,
            "mean_matched_context": float(np.mean(matched_lengths))
            if matched_lengths
            else 0.0,
        }
        return output, stats


def load_pairs(path: Path) -> List[Dict]:
    return list(iter_jsonl(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--pair", action="store_true",
                        help="use the prompt->response pair corpus instead of full conversations")
    parser.add_argument("--prompts", type=int, default=20)
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-weight", type=int, default=1000)
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--semantic-weight", type=int, default=500,
                        help="0 = lexical only, 1000 = Word2Bits only")
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--history", action="store_true",
                        help="use the full dialogue context instead of the last user turn")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "artifacts" / "spike_sa.jsonl")
    args = parser.parse_args()

    vocab = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    token_file = "pair-tokens.u16" if args.pair else "train-tokens.u16"
    sa_file = "pair.sa.u32" if args.pair else "train.sa.u32"
    tokens = np.fromfile(args.data_dir / token_file, dtype=np.uint16)
    sa = np.fromfile(args.data_dir / sa_file, dtype=np.uint32)
    pairs = load_pairs(args.data_dir / "pairs.jsonl")
    eval_pairs = load_pairs(args.data_dir / "eval.jsonl")

    chat = SuffixArrayChat(tokens, sa, vocab)
    print(f"tokens={chat.n:,} sa={len(sa):,} pairs={len(pairs):,} eval={len(eval_pairs):,}")

    train_terms = [set(content_terms(pair["prompt_text"])) for pair in pairs]
    document_frequency: Dict[str, int] = {}
    for terms in train_terms:
        for term in terms:
            document_frequency[term] = document_frequency.get(term, 0) + 1
    idf = {
        term: max(1, int(1000 * math.log((len(pairs) + 1) / (count + 1))))
        for term, count in document_frequency.items()
    }
    vectors = (
        {}
        if args.no_semantic
        else load_word2bits(
            SCRIPT_DIR.parent.parent
            / "apps"
            / "only-gates-ai"
            / "src"
            / "assets"
            / "word-vectors.ts"
        )
    )
    train_semantic = [
        semantic_signature(pair["prompt_text"], idf, vectors) for pair in pairs
    ]

    user_id = vocab.index("<|user|>")
    assistant_id = vocab.index("<|assistant|>")

    def last_turn(context: Sequence[int]) -> List[int]:
        if args.history:
            return list(context)
        positions = [index for index, token in enumerate(context) if token == user_id]
        if not positions:
            return list(context)
        return list(context[positions[-1] + 1 :])

    rng = random.Random(args.seed)
    results = []
    for index, prompt in enumerate(eval_pairs[: args.prompts]):
        query_terms = set(content_terms(prompt["prompt_text"]))
        query_weight = sum(idf.get(term, 1) for term in query_terms)
        query_semantic = semantic_signature(prompt["prompt_text"], idf, vectors)
        scored = []
        for position, terms in enumerate(train_terms):
            shared = query_terms & terms
            lexical = 0
            if shared:
                lexical = sum(idf.get(term, 1) for term in shared)
                lexical = max(1, lexical * 1000 // (query_weight + 1))
            semantic = 0
            if query_semantic and train_semantic[position]:
                distance = (query_semantic ^ train_semantic[position]).bit_count()
                semantic = (64 - distance) * 1000 // 64
            if lexical == 0 and semantic == 0:
                continue
            weight = args.semantic_weight if not args.no_semantic else 0
            score = (lexical * (1000 - weight) + semantic * weight) // 1000
            scored.append((score, lexical, semantic, position))
        scored.sort(key=lambda item: (-item[0], item[3]))
        scored = scored[: args.top_k]
        retrieval = [
            (max(1, score * args.retrieval_weight // 1000), pairs[position]["response_ids"])
            for score, _lexical, _semantic, position in scored
        ]
        nearest = pairs[scored[0][3]] if scored else None

        context = last_turn(prompt["context_ids"])
        generated, stats = chat.generate(
            context,
            args.max_new,
            rng,
            retrieval=() if args.no_retrieval else retrieval,
            retrieval_weight=0 if args.no_retrieval else 1,
            greedy=args.retrieval_only,
            max_context=64,
        )
        if args.retrieval_only and nearest is not None:
            generated = list(nearest["response_ids"])
            stats = {"mean_range": 0.0, "mean_matched_context": 0.0}
        record = {
            "id": prompt.get("id"),
            "source": prompt.get("source"),
            "prompt": prompt["prompt_text"],
            "reference": prompt["response_text"],
            "nearest_prompt": nearest["prompt_text"] if nearest else None,
            "nearest_response": nearest["response_text"] if nearest else None,
            "nearest_score": scored[0][0] if scored else None,
            "nearest_lexical": scored[0][1] if scored else None,
            "nearest_semantic": scored[0][2] if scored else None,
            "generated": detokenize(vocab[token] for token in generated),
            "generated_tokens": len(generated),
            "stats": stats,
        }
        results.append(record)
        print("\n" + "=" * 78)
        print(
            f"[{index + 1}] source={record['source']} "
            f"nearest_score={record['nearest_score']} "
            f"(lex={record['nearest_lexical']}, sem={record['nearest_semantic']})"
        )
        print("PROMPT   :", record["prompt"][:300].replace("\n", " "))
        print("REFERENCE:", record["reference"][:300].replace("\n", " "))
        print("NEAREST  :", (record["nearest_response"] or "")[:300].replace("\n", " "))
        print(f"GENERATED (matched context ~{stats['mean_matched_context']:.1f}, range ~{stats['mean_range']:.0f}):")
        print(record["generated"][:500])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
