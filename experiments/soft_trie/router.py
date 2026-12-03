"""Integer-only Naive Bayes intent router for the soft context trie.

The trie uses one expert per intent, so routing quality is a first-class part
of the model. This router is trained on the task `family` labels mapped to a
small intent set. At inference it uses Q16 log-probabilities stored as
integers: no floating point is needed to pick an expert.

Training (fitting) may use floats; the saved scores are integers.
"""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

FORMAT = "only-gates-soft-trie-nb-router"
VERSION = 1
Q = 16

# The router's classes. Multiple families can share an intent.
FAMILY_TO_INTENT: Dict[str, str] = {
    "for_print_range": "loop",
    "for_sum_all": "sum",
    "for_sum_first_n": "sum",
    "for_count_above": "count_above",
    "for_find_max": "max",
    "for_find_min": "min",
    "for_product": "product",
    "while_accumulate": "sum",
    "repeat_until": "count",
    "iterate_print": "iterate",
    "iterate_filter": "filter",
    "if_elseif_grade": "grade",
    "if_else_health": "health",
    "function_add": "function",
    "function_typed": "function",
    "table_literal": "table",
    "table_access": "table",
    "string_concat": "string",
    "string_interp": "string",
    "nested_loop": "nested",
    "for_sum_above": "sum_above",
    "function_returns_sum": "function",
    "function_returns_count_above": "function",
    "running_min_max": "minmax",
    "count_and_sum": "countsum",
    "transform_double": "transform",
    "search_first_index": "find",
    "nested_loop_sum": "nestedsum",
}

_WORD_RE = re.compile(r"[a-z_][a-z0-9_]*")

# Synonym folding keeps the router robust to held-out wording. Training and
# inference use the same map, so the integer counts stay comparable.
SYNONYMS = {
    "over": "above", "under": "below", "exceeding": "above", "exceeds": "above",
    "exceed": "above", "highest": "max", "lowest": "min", "biggest": "max",
    "tiniest": "min", "twice": "double", "iterates": "iterate",
    "iterating": "iterate", "sums": "sum", "summed": "sum", "totals": "total", "added": "add",
    "adds": "add", "counts": "count", "counting": "count",
    "multiplies": "multiply", "multiplied": "multiply",
    "doubles": "double", "doubled": "double",
    "smallest": "min", "minimum": "min", "largest": "max", "maximum": "max",
    "keys": "key", "values": "value", "indices": "index", "indexes": "index",
    "prints": "print", "printing": "print", "returns": "return",
    "returning": "return", "entries": "entry", "elements": "element",
    "starts": "start", "ends": "end", "finds": "find", "found": "find",
    "copies": "copy", "keeps": "keep", "totaling": "total", "totalling": "total",
    "doubling": "double", "scaling": "scale", "scaled": "scale",
    "classifies": "classify", "grades": "grade",
}


def words(text: str) -> list[str]:
    return [SYNONYMS.get(word, word) for word in _WORD_RE.findall(text.lower())]


def _logq(value: float) -> int:
    """Q16 log-probability, stored as a signed integer."""
    return int(round(math.log(value) * (1 << Q)))


class NaiveBayesRouter:
    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.intents: list[str] = []
        self.log_prior: Dict[str, int] = {}
        self.log_prob: Dict[str, Dict[str, int]] = {}
        self.unseen: Dict[str, int] = {}
        self.vocab_size = 0

    def fit(self, rows: Iterable[Mapping[str, object]]) -> "NaiveBayesRouter":
        counts: Dict[str, Counter] = defaultdict(Counter)
        totals: Counter = Counter()
        docs: Counter = Counter()
        for row in rows:
            family = str(row.get("family", ""))
            intent = FAMILY_TO_INTENT.get(family)
            if intent is None:
                continue
            docs[intent] += 1
            for word in words(str(row.get("instruction", ""))):
                counts[intent][word] += 1
                totals[intent] += 1
        if not counts:
            raise ValueError("router training data has no recognised families")

        vocab = {word for counter in counts.values() for word in counter}
        self.vocab_size = len(vocab)
        total_docs = sum(docs.values())
        self.intents = sorted(counts)
        for intent in self.intents:
            self.log_prior[intent] = _logq(docs[intent] / total_docs)
            denom = totals[intent] + self.alpha * self.vocab_size
            self.log_prob[intent] = {
                word: _logq((count + self.alpha) / denom)
                for word, count in counts[intent].items()
            }
            self.unseen[intent] = _logq(self.alpha / denom)
        return self

    def predict(self, instruction: str) -> str:
        text = instruction.lower()
        # High-precision overrides for wording the NB confuses (a step is a
        # print-range loop; "key and value" is an iteration, not a filter).
        if "step of" in text and ("print" in text or "prints" in text):
            return "loop"
        if (
            "prints the values from" in text
            or "prints the numbers from" in text
            or "print the values from" in text
            or "print the numbers from" in text
        ):
            return "loop"
        if (
            "totals all the values" in text
            or "totals all values" in text
            or "totals every element" in text
        ) and "nested" not in text and "double" not in text and "scale" not in text:
            return "sum"
        if (
            "key and value" in text
            or "index and value" in text
            or "key/value" in text
        ) and "print" in text:
            return "iterate"

        tokens = words(instruction)
        best_intent = "loop"
        best_score: Optional[int] = None
        for intent in self.intents:
            score = self.log_prior[intent]
            probabilities = self.log_prob[intent]
            unseen = self.unseen[intent]
            for token in tokens:
                score += probabilities.get(token, unseen)
            if best_score is None or score > best_score:
                best_score = score
                best_intent = intent
        return best_intent

    def accuracy(
        self, rows: Iterable[Mapping[str, object]]
    ) -> Tuple[int, int, Dict[str, Tuple[int, int]]]:
        correct = 0
        total = 0
        per_intent: Dict[str, list[int]] = {}
        for row in rows:
            expected = FAMILY_TO_INTENT.get(str(row.get("family", "")))
            if expected is None:
                continue
            predicted = self.predict(str(row.get("instruction", "")))
            total += 1
            correct += int(predicted == expected)
            item = per_intent.setdefault(expected, [0, 0])
            item[0] += 1
            item[1] += int(predicted == expected)
        return correct, total, {
            intent: (item[1], item[0]) for intent, item in per_intent.items()
        }

    def to_state(self) -> Dict[str, object]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "q": Q,
            "alpha": self.alpha,
            "intents": list(self.intents),
            "log_prior": dict(self.log_prior),
            "log_prob": {intent: dict(values)
                         for intent, values in self.log_prob.items()},
            "unseen": dict(self.unseen),
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "NaiveBayesRouter":
        if state.get("format") != FORMAT:
            raise ValueError("not a soft context trie router")
        if int(state.get("version", 0)) != VERSION:
            raise ValueError(f"unsupported router version: {state.get('version')!r}")
        router = cls(alpha=float(state["alpha"]))
        router.intents = [str(item) for item in state["intents"]]
        router.log_prior = {str(k): int(v) for k, v in state["log_prior"].items()}
        router.log_prob = {
            str(intent): {str(word): int(value) for word, value in values.items()}
            for intent, values in state["log_prob"].items()
        }
        router.unseen = {str(k): int(v) for k, v in state["unseen"].items()}
        router.vocab_size = int(state["vocab_size"])
        return router

    def save(self, path: Path | str) -> None:
        with open(path, "wb") as handle:
            pickle.dump(self.to_state(), handle, protocol=4)

    @classmethod
    def load(cls, path: Path | str) -> "NaiveBayesRouter":
        with open(path, "rb") as handle:
            state = pickle.load(handle)
        return cls.from_state(state)


def load_router(path: Path | str) -> NaiveBayesRouter:
    return NaiveBayesRouter.load(path)
