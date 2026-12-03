"""Integer-only probabilistic context trie.

The trie is indexed by *history*, not by corpus prefix. A path from the root
reads the most recent token first, so a node at depth ``d`` is the context made
of the last ``d`` tokens. The trie parent drops the oldest token, which makes
parent links the backoff chain; walking a new history newest-first therefore
visits contexts of length 1, 2, ... and the deepest node reached is the longest
known suffix.

Each node keeps a separate ``next token -> count`` distribution. Sampling is
integer subtraction; path scores are Q16 fractions. Training-time pruning may
use floats (KL gain), but the exported model is integers only.
"""

from __future__ import annotations

import heapq
import math
import pickle
import random
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = 0
Q16 = 1 << 16


class Node:
    __slots__ = ("token", "parent", "depth", "children", "next_counts", "count")

    def __init__(self, token: int, parent: int, depth: int) -> None:
        # ``token`` is the oldest token of this node's context, i.e. the edge
        # label from ``parent``. Root uses -1.
        self.token = token
        self.parent = parent
        self.depth = depth
        # Extend the context backwards (add an older token).
        self.children: Dict[int, int] = {}
        # P(next | this context).
        self.next_counts: Dict[int, int] = {}
        self.count = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Node(token={self.token}, parent={self.parent}, depth={self.depth}, "
            f"count={self.count}, next={len(self.next_counts)})"
        )


class ContextTrie:
    def __init__(self, max_depth: int = 8) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        self.max_depth = max_depth
        self.nodes: List[Node] = [Node(-1, -1, 0)]
        self._extend_cache: Dict[Tuple[int, int], int] = {}
        self._frozen = False

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _child(self, node: int, token: int) -> int:
        existing = self.nodes[node].children.get(token)
        if existing is not None:
            return existing
        child = len(self.nodes)
        self.nodes.append(Node(token, node, self.nodes[node].depth + 1))
        self.nodes[node].children[token] = child
        return child

    def _observe(self, node: int, token: int, weight: int) -> None:
        counts = self.nodes[node].next_counts
        counts[token] = counts.get(token, 0) + weight
        self.nodes[node].count += weight

    def add_sequence(self, tokens: Sequence[int], weight: int = 1) -> None:
        """Add every context ending at ``i-1`` and predict ``tokens[i]``."""
        self._frozen = False
        self._extend_cache.clear()
        for i in range(1, len(tokens)):
            next_token = tokens[i]
            # Unigram / empty context.
            self._observe(ROOT, next_token, weight)
            node = ROOT
            for d in range(min(self.max_depth, i)):
                node = self._child(node, tokens[i - 1 - d])
                self._observe(node, next_token, weight)

    def freeze(self) -> None:
        self._frozen = True
        self._extend_cache.clear()

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def find_node(self, tokens: Sequence[int], end: Optional[int] = None) -> int:
        """Return the deepest known context ending at ``end`` (newest first walk)."""
        if end is None:
            end = len(tokens)
        end = min(max(end, 0), len(tokens))
        node = ROOT
        for d in range(1, min(self.max_depth, end) + 1):
            child = self.nodes[node].children.get(tokens[end - d])
            if child is None:
                break
            node = child
        return node

    def find_context(self, context: Sequence[int]) -> int:
        """Longest suffix of ``context`` that exists as a node."""
        node = ROOT
        for token in reversed(context):
            child = self.nodes[node].children.get(token)
            if child is None:
                break
            node = child
        return node

    def context_tokens(self, node: int) -> Tuple[int, ...]:
        """Return the node's context oldest-first.

        The parent chain collects the oldest edge first, so no reversal is
        needed: root -> newest -> ... -> oldest stores tokens as
        ``oldest -> ... -> newest`` when read from the node back to the root.
        """
        out: List[int] = []
        while node != ROOT:
            out.append(self.nodes[node].token)
            node = self.nodes[node].parent
        return tuple(out)

    def extend(self, node: int, token: int) -> int:
        """Append ``token`` as the new most recent token and find the node.

        Returns the longest known suffix of the extended context, which may be
        shorter than the requested context (backoff). This is the operation a
        transformer would call "advance one position".
        """
        if self._frozen:
            cached = self._extend_cache.get((node, token))
            if cached is not None:
                return cached
        context = self.context_tokens(node) + (token,)
        result = self.find_context(context)
        if self._frozen and len(self._extend_cache) < 4_000_000:
            self._extend_cache[(node, token)] = result
        return result

    def chain(self, node: int) -> List[int]:
        """Backoff chain, deepest context first, ending at ROOT."""
        out: List[int] = []
        while True:
            out.append(node)
            if node == ROOT:
                return out
            node = self.nodes[node].parent

    # ------------------------------------------------------------------
    # Distributions
    # ------------------------------------------------------------------

    def _hard_backoff_node(self, node: int) -> int:
        while node != ROOT and not self.nodes[node].next_counts:
            node = self.nodes[node].parent
        return node

    def distribution(
        self,
        node: int,
        attention: bool = False,
        banned: Optional[Set[int]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[int, int]:
        """Return integer weights for the next token.

        With ``attention=False`` this is hard PPM-style backoff: the deepest
        context with observations wins. With ``attention=True`` it is a Q15
        geometric mixture over the whole matched-context chain, deeper
        contexts weighted more.
        """
        if not attention:
            source = self._hard_backoff_node(node)
            counts = self.nodes[source].next_counts
            weights = {
                token: count
                for token, count in counts.items()
                if banned is None or token not in banned
            }
        else:
            chain = self.chain(node)
            levels = len(chain)
            denom = (1 << levels) - 1  # sum of 2**k for k in 0..levels-1
            weights: Dict[int, int] = {}
            for position, level_node in enumerate(chain):
                counts = self.nodes[level_node].next_counts
                total = self.nodes[level_node].count
                if not counts or total <= 0:
                    continue
                alpha = ((1 << (levels - 1 - position)) << 15) // denom
                if alpha <= 0:
                    continue
                for token, count in counts.items():
                    if banned is not None and token in banned:
                        continue
                    weights[token] = weights.get(token, 0) + (alpha * count) // total

        if top_k is not None and len(weights) > top_k:
            weights = dict(
                sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            )
        if not weights:
            # The trie can be empty or the only candidates are banned.
            fallback = self.nodes[ROOT].next_counts
            weights = {
                token: count
                for token, count in fallback.items()
                if banned is None or token not in banned
            }
        return weights

    def score(self, node: int, token: int, attention: bool = False) -> int:
        """Q16 probability of ``token`` given the context, 0 if unseen."""
        weights = self.distribution(node, attention=attention)
        total = sum(weights.values())
        if total <= 0:
            return 0
        weight = weights.get(token, 0)
        if weight <= 0:
            return 0
        return (weight * Q16 + total // 2) // total

    def sample(
        self,
        node: int,
        rng: random.Random,
        attention: bool = False,
        banned: Optional[Set[int]] = None,
        top_k: Optional[int] = None,
    ) -> int:
        weights = self.distribution(
            node, attention=attention, banned=banned, top_k=top_k
        )
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("cannot sample from an empty trie")
        # Deterministic tie order: smallest token first.
        items = sorted(weights.items())
        r = rng.randrange(total)
        for token, weight in items:
            if r < weight:
                return token
            r -= weight
        return items[-1][0]

    # ------------------------------------------------------------------
    # Look-ahead and generation
    # ------------------------------------------------------------------

    def lookahead(
        self,
        node: int,
        depth: int,
        beam: int = 1,
        branch: int = 4,
        attention: bool = False,
        banned: Optional[Set[int]] = None,
    ) -> List[Tuple[int, Tuple[int, ...], int]]:
        """Expand candidate futures and return ``(score_q16, tokens, node)``.

        Missing continuations are scored through their longest known suffix
        (``extend`` falls back), which is the mechanism for borrowing a
        subtree seen under another context.
        """
        if depth <= 0:
            return [(Q16, (), node)]

        hypotheses: List[Tuple[int, Tuple[int, ...], int]] = [(Q16, (), node)]
        for _ in range(depth):
            candidates: List[Tuple[int, Tuple[int, ...], int]] = []
            for score, tokens, current in hypotheses:
                weights = self.distribution(
                    current, attention=attention, banned=banned
                )
                total = sum(weights.values())
                if total <= 0:
                    continue
                ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
                for token, weight in ranked[:branch]:
                    next_score = (score * weight + total // 2) // total
                    if next_score <= 0:
                        continue
                    next_node = self.extend(current, token)
                    candidates.append((next_score, tokens + (token,), next_node))
            if not candidates:
                break
            candidates.sort(key=lambda item: (-item[0], item[1]))
            hypotheses = candidates[: max(1, beam)]
        return hypotheses

    def rank_next(
        self,
        node: int,
        depth: int,
        beam: int = 4,
        branch: int = 4,
        attention: bool = False,
        banned: Optional[Set[int]] = None,
    ) -> List[Tuple[int, int]]:
        """Best look-ahead score per immediate next token, descending."""
        best: Dict[int, int] = {}
        for score, tokens, _ in self.lookahead(
            node,
            depth,
            beam=beam,
            branch=branch,
            attention=attention,
            banned=banned,
        ):
            if not tokens:
                continue
            token = tokens[0]
            if score > best.get(token, -1):
                best[token] = score
        return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))

    def generate(
        self,
        node: int,
        max_new: int,
        rng: Optional[random.Random] = None,
        attention: bool = False,
        lookahead: int = 0,
        beam: int = 4,
        branch: int = 4,
        banned: Optional[Set[int]] = None,
        stop: Optional[int] = None,
        greedy: bool = False,
    ) -> Tuple[List[int], int]:
        """Autoregressive decode. Returns ``(tokens, final_node)``."""
        rng = rng or random.Random(0)
        out: List[int] = []
        current = node
        for _ in range(max_new):
            if lookahead > 0:
                ranked = self.rank_next(
                    current,
                    lookahead,
                    beam=beam,
                    branch=branch,
                    attention=attention,
                    banned=banned,
                )
                if not ranked:
                    break
                if greedy:
                    token = ranked[0][0]
                else:
                    total = sum(score for _, score in ranked)
                    r = rng.randrange(total)
                    token = ranked[-1][0]
                    for candidate, score in ranked:
                        if r < score:
                            token = candidate
                            break
                        r -= score
            else:
                if greedy:
                    weights = self.distribution(
                        current, attention=attention, banned=banned
                    )
                    if not weights:
                        break
                    token = min(weights.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                else:
                    token = self.sample(
                        current,
                        rng,
                        attention=attention,
                        banned=banned,
                    )
            out.append(token)
            if stop is not None and token == stop:
                break
            current = self.extend(current, token)
        return out, current

    # ------------------------------------------------------------------
    # Pruning (lossy, training-time)
    # ------------------------------------------------------------------

    def _info_gain(self, node: int) -> float:
        """KL(P_node || P_parent) with add-one smoothing."""
        parent = self.nodes[node].parent
        if parent < 0 or not self.nodes[node].next_counts:
            return 0.0
        if not self.nodes[parent].next_counts:
            return 0.0
        counts = self.nodes[node].next_counts
        parent_counts = self.nodes[parent].next_counts
        vocab = set(counts) | set(parent_counts)
        if not vocab:
            return 0.0
        alpha = 1.0
        denom = self.nodes[node].count + alpha * len(vocab)
        parent_denom = self.nodes[parent].count + alpha * len(vocab)
        gain = 0.0
        for token in vocab:
            p = (counts.get(token, 0) + alpha) / denom
            q = (parent_counts.get(token, 0) + alpha) / parent_denom
            gain += p * math.log(p / q)
        return gain

    def prune(
        self,
        min_count: int = 1,
        max_nodes: Optional[int] = None,
        gain_delta: float = 0.0,
        keep_top_gain: bool = True,
    ) -> "ContextTrie":
        """Return a pruned copy. Floats are allowed here; inference stays int.

        A node survives if it has at least ``min_count`` observations and its
        distribution differs from its backoff parent by ``gain_delta``. When
        ``max_nodes`` is set, the highest ``count * gain`` nodes win and their
        ancestors are kept so every retained node stays reachable.
        """
        if max_nodes is not None and max_nodes < 1:
            raise ValueError("max_nodes must be >= 1")

        scored: List[Tuple[float, int]] = []
        for index in range(1, len(self.nodes)):
            node = self.nodes[index]
            if node.count < min_count or not node.next_counts:
                continue
            gain = self._info_gain(index)
            if gain < gain_delta:
                continue
            scored.append((node.count * (gain + 1e-9), index))

        if keep_top_gain:
            scored.sort(key=lambda item: (-item[0], item[1]))

        keep: Set[int] = {ROOT}
        for score, index in scored:
            del score
            if max_nodes is not None and len(keep) >= max_nodes:
                break
            chain: List[int] = []
            cursor = index
            while cursor != ROOT and cursor not in keep:
                chain.append(cursor)
                cursor = self.nodes[cursor].parent
            if max_nodes is not None and len(keep) + len(chain) > max_nodes:
                continue
            keep.update(chain)

        return self._rebuild(keep)

    def _rebuild(self, keep: Set[int]) -> "ContextTrie":
        pruned = ContextTrie(self.max_depth)
        mapping: Dict[int, int] = {ROOT: ROOT}
        queue: List[int] = [ROOT]
        head = 0
        while head < len(queue):
            old = queue[head]
            head += 1
            new = mapping[old]
            old_node = self.nodes[old]
            # Keep the root's unigram distribution too.
            pruned.nodes[new].next_counts = dict(old_node.next_counts)
            pruned.nodes[new].count = old_node.count
            for token, child in old_node.children.items():
                if child not in keep:
                    continue
                new_child = pruned._child(new, token)
                mapping[child] = new_child
                queue.append(child)
        pruned.freeze()
        return pruned

    # ------------------------------------------------------------------
    # Stats and persistence
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, int]:
        child_edges = sum(len(node.children) for node in self.nodes)
        next_edges = sum(len(node.next_counts) for node in self.nodes)
        max_depth = max(node.depth for node in self.nodes)
        total = self.nodes[ROOT].count
        return {
            "nodes": len(self.nodes),
            "context_edges": child_edges,
            "next_edges": next_edges,
            "max_depth": max_depth,
            "root_observations": total,
        }

    def to_state(self) -> Dict[str, object]:
        return {
            "version": 1,
            "max_depth": self.max_depth,
            "nodes": [
                (node.token, node.parent, node.depth, node.children,
                 node.next_counts, node.count)
                for node in self.nodes
            ],
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "ContextTrie":
        if state.get("version") != 1:
            raise ValueError(f"unsupported trie version: {state.get('version')!r}")
        trie = cls(max_depth=int(state["max_depth"]))
        trie.nodes = []
        for token, parent, depth, children, next_counts, count in state["nodes"]:
            node = Node(int(token), int(parent), int(depth))
            node.children = dict(children)
            node.next_counts = dict(next_counts)
            node.count = int(count)
            trie.nodes.append(node)
        trie.freeze()
        return trie

    def save(self, path) -> None:
        with open(path, "wb") as handle:
            pickle.dump(self.to_state(), handle, protocol=4)

    @classmethod
    def load(cls, path) -> "ContextTrie":
        with open(path, "rb") as handle:
            state = pickle.load(handle)
        return cls.from_state(state)


class TrieBundle:
    """A router-selected bundle of per-intent expert tries."""

    FORMAT = "only-gates-soft-trie-bundle"

    def __init__(self, max_depth: int = 32) -> None:
        self.max_depth = max_depth
        self.tries: Dict[str, ContextTrie] = {}
        self.fallback: Optional[ContextTrie] = None

    def add(self, intent: str, tokens: Sequence[int], weight: int = 1) -> None:
        trie = self.tries.get(intent)
        if trie is None:
            trie = ContextTrie(self.max_depth)
            self.tries[intent] = trie
        trie.add_sequence(tokens, weight)

    def freeze(self) -> None:
        for trie in self.tries.values():
            trie.freeze()
        if self.fallback is not None:
            self.fallback.freeze()

    def get(self, intent: str) -> ContextTrie:
        trie = self.tries.get(intent)
        if trie is not None:
            return trie
        if self.fallback is not None:
            return self.fallback
        if not self.tries:
            raise ValueError("trie bundle is empty")
        return max(self.tries.values(), key=lambda candidate: len(candidate.nodes))

    def prune(
        self, min_count: int = 1, max_nodes: Optional[int] = None,
        gain_delta: float = 0.0,
    ) -> "TrieBundle":
        pruned = TrieBundle(self.max_depth)
        for intent, trie in self.tries.items():
            pruned.tries[intent] = trie.prune(
                min_count=min_count, max_nodes=max_nodes, gain_delta=gain_delta
            )
        if self.fallback is not None:
            pruned.fallback = self.fallback.prune(
                min_count=min_count, max_nodes=max_nodes, gain_delta=gain_delta
            )
        return pruned

    def stats(self) -> Dict[str, object]:
        per_intent = {
            intent: trie.stats() for intent, trie in sorted(self.tries.items())
        }
        return {
            "format": self.FORMAT,
            "intents": len(self.tries),
            "nodes": sum(item["nodes"] for item in per_intent.values()),
            "tries": per_intent,
        }

    def to_state(self) -> Dict[str, object]:
        return {
            "format": self.FORMAT,
            "version": 1,
            "max_depth": self.max_depth,
            "fallback": self.fallback.to_state() if self.fallback else None,
            "tries": {
                intent: trie.to_state() for intent, trie in self.tries.items()
            },
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "TrieBundle":
        if state.get("format") != cls.FORMAT:
            raise ValueError("not a soft context trie bundle")
        bundle = cls(max_depth=int(state["max_depth"]))
        bundle.tries = {
            str(intent): ContextTrie.from_state(trie_state)
            for intent, trie_state in state["tries"].items()
        }
        fallback = state.get("fallback")
        if fallback:
            bundle.fallback = ContextTrie.from_state(fallback)
        return bundle

    def save(self, path) -> None:
        with open(path, "wb") as handle:
            pickle.dump(self.to_state(), handle, protocol=4)

    @classmethod
    def load(cls, path) -> "TrieBundle":
        with open(path, "rb") as handle:
            state = pickle.load(handle)
        return cls.from_state(state)


def load_trie_or_bundle(path) -> ContextTrie | TrieBundle:
    with open(path, "rb") as handle:
        state = pickle.load(handle)
    if isinstance(state, dict) and state.get("format") == TrieBundle.FORMAT:
        return TrieBundle.from_state(state)
    return ContextTrie.from_state(state)


def build_from_sequences(
    sequences: Iterable[Sequence[int]], max_depth: int = 8
) -> ContextTrie:
    trie = ContextTrie(max_depth=max_depth)
    for sequence in sequences:
        trie.add_sequence(sequence)
    trie.freeze()
    return trie
