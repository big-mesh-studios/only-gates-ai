#!/usr/bin/env python3
"""Integer-friendly source/topic router for the chat-trie retrieval spike.

The router predicts a coarse topic group from the prompt words. Retrieval is
then restricted to that group (or the top two groups when the margin is small).
The labels are bootstrapped from prompt keywords and the OpenHermes source
metadata; the router learns the prompt side.

The Python spike uses float logs; the production C router can use the same
counts with a Q16 log table, like the Luau router.
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from spike_sa import content_terms  # noqa: E402

GROUPS = ("code", "math", "writing", "factual", "general", "other")

_CODE = {
    "code", "python", "javascript", "typescript", "java", "php", "sql", "rust",
    "node", "react", "api", "class", "function", "method", "variable", "array",
    "algorithm", "program", "compile", "bug", "error", "debug", "html", "css",
    "regex", "database", "query", "server", "client", "frontend", "backend",
    "library", "module", "import", "return", "loop", "list", "dictionary",
}
_MATH = {
    "math", "mathematics", "solve", "equation", "calculate", "calculation",
    "number", "numbers", "probability", "geometry", "algebra", "integral",
    "derivative", "matrix", "ramsey", "graph", "vertex", "vertices", "angle",
    "triangle", "percent", "percentage", "arithmetic", "theorem", "proof",
    "fraction", "decimal", "statistics", "average", "mean", "median",
}
_WRITING = {
    "story", "poem", "poetry", "speech", "letter", "imagine", "dialogue",
    "character", "roleplay", "fiction", "narrative", "screenplay", "lyrics",
    "email", "apology", "complaint", "essay", "blog", "review",
}
_FACTUAL = {
    "who", "history", "born", "capital", "population", "war", "president",
    "film", "movie", "album", "book", "novel", "football", "player", "team",
    "species", "country", "city", "company", "founded", "located", "died",
    "olympic", "champion", "scientist", "inventor", "author", "actor",
}
_GENERAL = {
    "explain", "list", "summarize", "summary", "translate", "rewrite",
    "benefits", "advantages", "disadvantages", "how", "why", "what", "define",
    "definition", "describe", "compare", "difference", "example", "examples",
    "recommend", "advice", "tips", "steps", "guide", "help",
}


def _has(text: str, words: Sequence[str]) -> bool:
    return any(word in text for word in words)


def source_group(source: str) -> str:
    source = (source or "").lower()
    if _has(source, ("code", "glaive", "python", "sql", "programming", "camelai",
                     "leetcode", "api", "javascript", "evol_instruct_code")):
        return "code"
    if _has(source, ("math", "gsm", "numina", "metamath", "theorem", "algebra",
                     "arithmetic", "geometry", "science")):
        return "math"
    if _has(source, ("roleplay", "chub", "puffin", "lima", "rpg", "character")):
        return "writing"
    if _has(source, ("wikipedia", "trivia", "facts", "jeopardy", "hellaswag",
                     "openbook", "airoboros", "history", "bio")):
        return "factual"
    if _has(source, ("alpaca", "cot", "flan", "dolly", "oasst", "evol",
                     "sharegpt", "gpt4", "general", "instruction")):
        return "general"
    return "other"


def prompt_group(prompt: str) -> str:
    terms = set(content_terms(prompt))
    if terms & _CODE:
        return "code"
    if terms & _MATH:
        return "math"
    if terms & _WRITING:
        return "writing"
    if terms & _FACTUAL:
        return "factual"
    if terms & _GENERAL:
        return "general"
    return "other"


def group_for(source: str, prompt: str) -> str:
    """Prompt content wins; source metadata is the fallback."""
    group = prompt_group(prompt)
    if group != "other":
        return group
    group = source_group(source)
    return group if group != "other" else "other"


class SourceRouter:
    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.groups: List[str] = []
        self.log_prior: Dict[str, float] = {}
        self.log_prob: Dict[str, Dict[str, float]] = {}
        self.unseen: Dict[str, float] = {}
        self.vocab_size = 0

    def fit(self, rows: Iterable[Mapping[str, str]]) -> "SourceRouter":
        counts: Dict[str, Counter] = defaultdict(Counter)
        totals: Counter = Counter()
        docs: Counter = Counter()
        for row in rows:
            group = row["group"]
            docs[group] += 1
            for term in content_terms(row["prompt_text"]):
                counts[group][term] += 1
                totals[group] += 1
        vocab = {term for counter in counts.values() for term in counter}
        self.vocab_size = len(vocab)
        total_docs = sum(docs.values())
        self.groups = sorted(counts)
        for group in self.groups:
            self.log_prior[group] = math.log(docs[group] / total_docs)
            denominator = totals[group] + self.alpha * self.vocab_size
            self.log_prob[group] = {
                term: math.log((count + self.alpha) / denominator)
                for term, count in counts[group].items()
            }
            self.unseen[group] = math.log(self.alpha / denominator)
        return self

    def scores(self, prompt: str) -> List[Tuple[str, float]]:
        terms = content_terms(prompt)
        result = []
        for group in self.groups:
            score = self.log_prior[group]
            probabilities = self.log_prob[group]
            unseen = self.unseen[group]
            for term in terms:
                score += probabilities.get(term, unseen)
            result.append((group, score))
        result.sort(key=lambda item: -item[1])
        return result

    def predict(self, prompt: str) -> Tuple[str, float]:
        scored = self.scores(prompt)
        if not scored:
            return "other", 0.0
        margin = scored[0][1] - (scored[1][1] if len(scored) > 1 else scored[0][1])
        return scored[0][0], margin

    def top_groups(self, prompt: str, count: int = 2) -> List[str]:
        return [group for group, _ in self.scores(prompt)[:count]]

    def accuracy(self, rows: Iterable[Mapping[str, str]]):
        total = 0
        correct = 0
        per_group: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for row in rows:
            expected = row["group"]
            predicted, _ = self.predict(row["prompt_text"])
            total += 1
            correct += int(predicted == expected)
            item = per_group[expected]
            item[0] += 1
            item[1] += int(predicted == expected)
        return correct, total, {
            group: (item[1], item[0]) for group, item in per_group.items()
        }


def group_rows(pairs: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    # An explicit "group" (e.g. from the teacher merge) wins over heuristics.
    return [
        {
            "prompt_text": pair["prompt_text"],
            "group": pair.get("group")
            or group_for(pair.get("source", "unknown"), pair["prompt_text"]),
        }
        for pair in pairs
    ]
