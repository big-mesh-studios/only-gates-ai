#!/usr/bin/env python3
"""Soft-CNF experiment.

A clause is a soft OR of k literals::

    clause_c(x) = 1 - prod_j (1 - g_{c,i_j} * literal_{c,j}(x))

and the formula is a soft AND of m clauses::

    f(x) = prod_c clause_c(x)

With binary inputs and hard gates this is exactly a k-CNF formula.  Training
learns, for every clause, which k variables to use and whether each one is
negated.  The experiment asks whether gradient descent can recover a planted
k-CNF from input/output examples.

The script is deliberately standalone (PyTorch + stdlib only) so it can be
pasted into a Colab cell or run locally.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class CNFTask:
    n: int
    m: int
    k: int
    clauses: tuple[tuple[tuple[int, int], ...], ...]
    X: torch.Tensor
    y: torch.Tensor

    @property
    def pos_frac(self) -> float:
        return float(self.y.mean())


def random_formula(n: int, m: int, k: int, rng: random.Random) -> tuple[tuple[tuple[int, int], ...], ...]:
    """A random k-CNF with distinct variables inside each clause."""
    clauses = []
    for _ in range(m):
        variables = rng.sample(range(n), k)
        clause = tuple(sorted((v, rng.randint(0, 1)) for v in variables))
        clauses.append(clause)
    return tuple(clauses)


def eval_formula(clauses: Sequence[Sequence[tuple[int, int]]], X: torch.Tensor) -> torch.Tensor:
    """Exact CNF evaluation on a batch of binary inputs.

    A literal is (variable, negated).  OR is max, AND is product.
    """
    out = torch.ones(X.shape[0], dtype=X.dtype, device=X.device)
    for clause in clauses:
        clause_value = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
        for variable, negated in clause:
            literal = 1.0 - X[:, variable] if negated else X[:, variable]
            clause_value = torch.maximum(clause_value, literal)
        out = out * clause_value
    return out


def make_task(
    n: int,
    m: int,
    k: int,
    seed: int,
    min_pos: float = 0.15,
    max_pos: float = 0.85,
    max_tries: int = 5000,
) -> CNFTask:
    """Plant a random k-CNF whose truth table is not too imbalanced."""
    rng = random.Random(seed)
    X = torch.tensor(list(itertools.product([0.0, 1.0], repeat=n)), dtype=torch.float32)
    for _ in range(max_tries):
        clauses = random_formula(n, m, k, rng)
        y = eval_formula(clauses, X)
        frac = float(y.mean())
        if min_pos < frac < max_pos:
            return CNFTask(n=n, m=m, k=k, clauses=clauses, X=X, y=y)
    raise RuntimeError(
        f"could not generate a formula with {min_pos} < positive fraction < {max_pos} "
        f"for n={n}, m={m}, k={k}, seed={seed}"
    )


def make_boolean_task(n: int, kind: str, seed: int = 0, k: int | None = None) -> CNFTask:
    """A non-CNF Boolean target, used to probe the layer's expressivity.

    kind:
        "random"      -- balanced random truth table
        "parity"      -- XOR of all n bits
        "majority"    -- at least ceil(n/2) ones
        "multiplexer" -- n = a + 2^a; first a bits select a data bit
    """
    X = torch.tensor(list(itertools.product([0.0, 1.0], repeat=n)), dtype=torch.float32)
    if kind == "random":
        rng = torch.Generator().manual_seed(seed)
        y = torch.zeros(X.shape[0])
        half = X.shape[0] // 2
        y[torch.randperm(X.shape[0], generator=rng)[:half]] = 1.0
    elif kind == "parity":
        y = (X.sum(dim=1) % 2.0)
    elif kind == "majority":
        y = (X.sum(dim=1) >= math.ceil(n / 2)).float()
    elif kind == "multiplexer":
        a = next((candidate for candidate in range(1, n) if candidate + 2**candidate == n), None)
        if a is None:
            raise ValueError(f"multiplexer needs n = a + 2^a, got {n}")
        selector = X[:, :a]
        data = X[:, a:]
        index = torch.zeros(X.shape[0], dtype=torch.long)
        for bit in range(a):
            index = index * 2 + selector[:, bit].long()
        y = data[torch.arange(X.shape[0]), index]
    else:
        raise ValueError(f"unknown boolean task: {kind}")
    # No planted CNF; formula metrics will still check logical equivalence.
    # `k` is the width of the learned clauses (not a property of the target).
    return CNFTask(n=n, m=0, k=k if k is not None else n, clauses=(), X=X, y=y)


def stratified_split(task: CNFTask, train_frac: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (train_idx, test_idx), keeping both classes in the train split."""
    g = torch.Generator().manual_seed(seed)
    y = task.y
    if train_frac >= 0.999:
        idx = torch.arange(len(y))
        return idx, idx
    pos_idx = torch.where(y > 0.5)[0]
    neg_idx = torch.where(y <= 0.5)[0]
    pos_idx = pos_idx[torch.randperm(len(pos_idx), generator=g)]
    neg_idx = neg_idx[torch.randperm(len(neg_idx), generator=g)]

    n_pos_train = int(round(train_frac * len(pos_idx)))
    n_neg_train = int(round(train_frac * len(neg_idx)))
    n_pos_train = min(max(n_pos_train, 1), len(pos_idx) - 1)
    n_neg_train = min(max(n_neg_train, 1), len(neg_idx) - 1)

    train_idx = torch.cat([pos_idx[:n_pos_train], neg_idx[:n_neg_train]])
    test_idx = torch.cat([pos_idx[n_pos_train:], neg_idx[n_neg_train:]])
    train_idx = train_idx[torch.randperm(len(train_idx), generator=g)]
    test_idx = test_idx[torch.randperm(len(test_idx), generator=g)]
    return train_idx, test_idx


def canonical_formula(clauses: Iterable[Iterable[tuple[int, int]]]) -> tuple[tuple[tuple[int, int], ...], ...]:
    return tuple(sorted(tuple(sorted(clause)) for clause in clauses))


def all_clauses(n: int, k: int) -> list[tuple[tuple[int, int], ...]]:
    """All k-literal clauses over n variables (distinct variables per clause)."""
    out = []
    for variables in itertools.combinations(range(n), k):
        for signs in itertools.product([0, 1], repeat=k):
            out.append(tuple(zip(variables, signs)))
    return out


def clause_value(clause: Sequence[tuple[int, int]], X: torch.Tensor) -> torch.Tensor:
    value = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
    for variable, negated in clause:
        literal = 1.0 - X[:, variable] if negated else X[:, variable]
        value = torch.maximum(value, literal)
    return value


@torch.no_grad()
def local_search(
    clauses: Sequence[Sequence[tuple[int, int]]],
    X: torch.Tensor,
    y: torch.Tensor,
    n: int,
    k: int,
    max_sweeps: int = 20,
    candidate_cache: dict | None = None,
) -> tuple[list[tuple[tuple[int, int], ...]], int]:
    """Greedy coordinate descent on the discrete CNF.

    Each step tries every possible k-literal clause in one clause position and
    keeps the one with the fewest misclassified assignments.  This is a cheap
    way to polish the basin found by gradient descent.
    """
    m = len(clauses)
    current = [tuple(clause) for clause in clauses]
    if candidate_cache is not None and (n, k) in candidate_cache:
        candidates, cand_values = candidate_cache[(n, k)]
    else:
        candidates = all_clauses(n, k)
        cand_values = torch.stack([clause_value(c, X) for c in candidates], dim=1)  # (B, C)
        if candidate_cache is not None:
            candidate_cache[(n, k)] = (candidates, cand_values)

    clause_values = torch.stack([clause_value(c, X) for c in current], dim=1)  # (B, m)
    formula = torch.prod(clause_values, dim=1)
    best_errors = int(((formula > 0.5) != (y > 0.5)).sum())

    for sweep in range(max_sweeps):
        improved = False
        for c in range(m):
            others = torch.prod(
                clause_values[:, torch.arange(m) != c], dim=1
            )  # (B,)
            formula_candidates = others.unsqueeze(1) * cand_values  # (B, C)
            errors = (((formula_candidates > 0.5) != (y > 0.5).unsqueeze(1)).sum(dim=0))
            best_candidate = int(errors.argmin())
            candidate_errors = int(errors[best_candidate])
            if candidate_errors < best_errors:
                current[c] = candidates[best_candidate]
                clause_values[:, c] = cand_values[:, best_candidate]
                best_errors = candidate_errors
                improved = True
        if not improved:
            break

    return current, best_errors


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def gumbel_like(x: torch.Tensor) -> torch.Tensor:
    u = torch.rand_like(x).clamp_(1e-8, 1 - 1e-8)
    return -torch.log(-torch.log(u))


def soft_and(clause: torch.Tensor, form: str = "product", tau: float = 0.1, blend: float = 0.5) -> torch.Tensor:
    """Differentiable AND over clauses.

    "product"  -- exact t-norm; gradients vanish exponentially with m
    "geomean"  -- product ** (1/m); exact on binary inputs, no underflow
    "softmin"  -- log-sum-exp approximation of min(clause)
    "mean"     -- additive surrogate (not exact, but never vanishes)
    "blend"    -- mix of geomean and softmin
    """
    m = clause.shape[1]
    if form == "product":
        return torch.prod(clause, dim=1)
    if form == "geomean":
        return torch.exp(torch.log(clause.clamp_min(1e-6)).mean(dim=1))
    if form == "mean":
        return clause.mean(dim=1)
    if form == "product_mean":
        # Weighted AND/multiply + additive vote.  At binary inputs a single
        # false clause still drives the result below 0.5 for blend >= 0.5,
        # while the mean term keeps gradients alive for every clause.
        return blend * torch.prod(clause, dim=1) + (1.0 - blend) * clause.mean(dim=1)
    if form == "product_times_mean":
        # Exact at binary inputs and multiplicative, so a single false clause
        # zeroes the product while the mean term still supplies a gradient.
        return torch.prod(clause, dim=1) * clause.mean(dim=1)
    if form in ("softmin", "blend"):
        raw = -tau * torch.logsumexp(-clause / tau, dim=1)
        denom = max(1.0 - tau * math.log(max(m, 2)), 0.05)
        sm = (raw / denom).clamp(0.0, 1.0)
        if form == "softmin":
            return sm
        geo = torch.exp(torch.log(clause.clamp_min(1e-6)).mean(dim=1))
        return blend * geo + (1.0 - blend) * sm
    raise ValueError(f"unknown AND form: {form}")


class SoftCNF(nn.Module):
    """A list of m learnable soft clauses.

    selection:
        "dense"  -- soft sigmoid gates, annealed towards 0/1
        "topk"   -- hard top-k in the forward pass, straight-through gradients
        "gumbel" -- stochastic top-k in the forward pass, straight-through gradients
    sign_mode:
        "soft"   -- sigmoid polarity, annealed towards 0/1
        "ste"    -- hard polarity in the forward pass, straight-through gradients
    """

    def __init__(
        self,
        n: int,
        m: int,
        k: int = 3,
        selection: str = "topk",
        sign_mode: str = "soft",
        init_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.n = n
        self.m = m
        self.k = k
        self.selection = selection
        self.sign_mode = sign_mode
        self.sel = nn.Parameter(torch.randn(m, n) * init_scale)
        self.sign = nn.Parameter(torch.randn(m, n) * init_scale)

    def _selection(self, tau: float, hard: bool, stochastic: bool) -> torch.Tensor:
        if self.selection == "dense":
            soft = torch.sigmoid(self.sel / tau)
            if hard:
                idx = self.sel.topk(self.k, dim=1).indices
                return torch.zeros_like(self.sel).scatter_(1, idx, 1.0)
            return soft

        if self.selection in ("topk", "gumbel"):
            scores = self.sel
            if stochastic and not hard and self.selection == "gumbel":
                scores = scores + gumbel_like(scores)
            idx = scores.topk(self.k, dim=1).indices
            mask = torch.zeros_like(self.sel).scatter_(1, idx, 1.0)
            if hard:
                return mask
            soft = torch.sigmoid(self.sel / tau)
            # Forward is the hard mask, backward is the soft gate.
            return mask + soft - soft.detach()

        raise ValueError(f"unknown selection mode: {self.selection}")

    def _sign(self, tau: float, hard: bool) -> torch.Tensor:
        soft = torch.sigmoid(self.sign / tau).clamp(1e-4, 1 - 1e-4)
        if hard:
            return (soft > 0.5).float()
        if self.sign_mode == "soft":
            return soft
        if self.sign_mode == "ste":
            hard_value = (soft > 0.5).float()
            return hard_value + soft - soft.detach()
        raise ValueError(f"unknown sign mode: {self.sign_mode}")

    def forward(
        self,
        x: torch.Tensor,
        tau_sel: float = 1.0,
        tau_sign: float = 1.0,
        hard: bool = False,
        stochastic: bool = False,
        clause_form: str = "product",
        or_tau: float = 0.2,
        or_blend: float = 0.5,
        and_form: str = "product",
        and_tau: float = 0.1,
        and_blend: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (formula, clause_values, selection_gates, negation_probs)."""
        g = self._selection(tau_sel, hard, stochastic)  # (m, n)
        p = self._sign(tau_sign, hard)  # (m, n), p=1 means negated

        # literal = x if p=0, 1-x if p=1, and a linear interpolation in between
        literal = p.unsqueeze(0) + (1.0 - 2.0 * p).unsqueeze(0) * x.unsqueeze(1)
        effective = g.unsqueeze(0) * literal  # (B, m, n)

        if hard or clause_form == "product":
            clause = 1.0 - torch.prod(1.0 - effective, dim=2)  # (B, m)
        elif clause_form == "logsumexp":
            # Gated smooth maximum.  The gate keeps unselected literals out of
            # the max, and the baseline makes an all-zero clause exactly zero.
            log_g = torch.log(g.clamp_min(1e-8))  # (m, n)
            logits = log_g.unsqueeze(0) + effective / or_tau
            lse = torch.logsumexp(logits, dim=2)  # (B, m)
            baseline = torch.logsumexp(log_g, dim=1).unsqueeze(0)  # (1, m)
            clause = (or_tau * (lse - baseline)).clamp(0.0, 1.0)
        elif clause_form == "softmax":
            log_g = torch.log(g.clamp_min(1e-8))
            logits = log_g.unsqueeze(0) + effective / or_tau
            weights = torch.softmax(logits, dim=2)
            clause = (weights * effective).sum(dim=2)
        elif clause_form == "softmin_neg":
            # OR(literals) = 1 - AND(not literals), with AND as a soft min.
            log_g = torch.log(g.clamp_min(1e-8))
            logits = log_g.unsqueeze(0) - (1.0 - effective) / or_tau
            lse = torch.logsumexp(logits, dim=2)
            baseline = torch.logsumexp(log_g, dim=1).unsqueeze(0)
            softmin = -or_tau * (lse - baseline)
            clause = (1.0 - softmin).clamp(0.0, 1.0)
        elif clause_form in ("product_mean", "prob_mean"):
            product_or = 1.0 - torch.prod(1.0 - effective, dim=2)
            mean_literal = effective.sum(dim=2) / g.sum(dim=1).clamp_min(1.0).unsqueeze(0)
            if clause_form == "product_mean":
                clause = (or_blend * product_or + (1.0 - or_blend) * mean_literal).clamp(0.0, 1.0)
            else:
                # Probabilistic OR of the product-OR and the mean literal.
                # Exact at binary inputs, and both terms carry gradients.
                clause = (1.0 - (1.0 - product_or) * (1.0 - mean_literal)).clamp(0.0, 1.0)
        elif clause_form == "sum":
            clause = effective.sum(dim=2).clamp(0.0, 1.0)
        elif clause_form == "max":
            clause = effective.max(dim=2).values
        else:
            raise ValueError(f"unknown clause form: {clause_form}")

        formula = soft_and(
            clause,
            form="product" if hard else and_form,
            tau=and_tau,
            blend=and_blend,
        )
        return formula, clause, g, p

    @torch.no_grad()
    def hard_clauses(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """The exact CNF represented by the current parameters."""
        idx = self.sel.topk(self.k, dim=1).indices
        negated = (torch.sigmoid(self.sign) > 0.5)
        clauses = []
        for c in range(self.m):
            clause = tuple(sorted((int(idx[c, j]), int(negated[c, idx[c, j]])) for j in range(self.k)))
            clauses.append(clause)
        return tuple(clauses)


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------


def cnf_loss(log_clause: torch.Tensor, y: torch.Tensor, margin: float = 5.0) -> torch.Tensor:
    """Margin loss on the log-product of clause values.

    For a positive example every clause should be true, so we minimise
    -sum_c log(clause_c).  For a negative example at least one clause should
    be false, so we push sum_c log(clause_c) below -margin.
    """
    s = log_clause.sum(dim=1)
    pos = y > 0.5
    loss_pos = F.softplus(-s)
    loss_neg = F.softplus(s + margin)
    pos_frac = y.mean().clamp(1e-4, 1 - 1e-4)
    w_pos = 0.5 / pos_frac
    w_neg = 0.5 / (1.0 - pos_frac)
    return (y * w_pos * loss_pos + (1.0 - y) * w_neg * loss_neg).mean()


def bce_loss(formula: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pos_frac = y.mean().clamp(1e-4, 1 - 1e-4)
    w_pos = 0.5 / pos_frac
    w_neg = 0.5 / (1.0 - pos_frac)
    weight = torch.where(y > 0.5, w_pos, w_neg)
    return F.binary_cross_entropy(formula.clamp(1e-6, 1 - 1e-6), y, weight=weight)


def exclusive_coverage_loss(clause: torch.Tensor, y: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Encourage every clause to be the *only* false clause on some negative.

    For an irredundant target CNF, every target clause has at least one
    assignment that satisfies all the other clauses and falsifies it.  This
    term gives each clause its own "territory" and discourages the redundant,
    implied clauses that plain product loss tends to learn.
    """
    neg = y <= 0.5
    if not bool(neg.any()):
        return clause.new_zeros(())
    c = clause[neg]  # (n_neg, m)
    log_c = torch.log(c.clamp_min(eps))
    log_1mc = torch.log((1.0 - c).clamp_min(eps))
    log_prod = log_c.sum(dim=1, keepdim=True)
    log_exclusive = log_1mc - log_c + log_prod  # (n_neg, m)
    # logsumexp over negatives approximates "best exclusive negative" per clause
    return -torch.logsumexp(log_exclusive, dim=0).mean()


def classification_metrics(formula: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    pred = (formula > 0.5).float()
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    tpr = tp / (tp + fn + 1e-12)
    tnr = tn / (tn + fp + 1e-12)
    acc = (tp + tn) / max(1.0, tp + tn + fp + fn)
    f1 = 2 * tp / max(1e-12, 2 * tp + fp + fn)
    return {
        "acc": acc,
        "bal_acc": 0.5 * (tpr + tnr),
        "tpr": tpr,
        "tnr": tnr,
        "f1": f1,
        "pred_pos_frac": float(pred.mean()),
    }


def formula_metrics(
    learned: Sequence[Sequence[tuple[int, int]]],
    target: Sequence[Sequence[tuple[int, int]]],
    X: torch.Tensor,
    y: torch.Tensor,
) -> dict[str, float]:
    learned_set = set(canonical_formula(learned))
    target_set = set(canonical_formula(target))
    inter = learned_set & target_set
    exact = learned_set == target_set
    exact_eval = bool(torch.equal(eval_formula(learned, X), y))
    return {
        "exact_formula": float(exact),
        "equivalent": float(exact_eval),
        "clause_precision": len(inter) / max(1, len(learned_set)),
        "clause_recall": len(inter) / max(1, len(target_set)),
        "num_unique_learned": float(len(learned_set)),
        "num_unique_target": float(len(target_set)),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class Config:
    name: str
    n: int = 8
    m: int = 16
    model_m: int | None = None  # number of learned clauses; None means task.m
    k: int = 3
    task_kind: str = "3sat"  # "3sat", "random", "parity", "majority", "multiplexer"
    train_frac: float = 1.0
    selection: str = "topk"
    sign_mode: str = "soft"
    epochs: int = 2000
    lr: float = 0.03
    tau_sel_start: float = 1.0
    tau_sel_end: float = 0.1
    tau_sign_start: float = 1.0
    tau_sign_end: float = 0.2
    lambda_card: float = 0.1
    lambda_bin: float = 0.0
    lambda_div: float = 0.0
    lambda_excl: float = 0.0
    margin: float = 5.0
    loss: str = "margin"
    clause_form: str = "product"
    or_tau: float = 0.2
    or_blend: float = 0.5
    and_form: str = "product"
    and_tau: float = 0.1
    and_blend: float = 0.5
    and_tau_start: float | None = None
    and_tau_end: float | None = None
    or_tau_start: float | None = None
    or_tau_end: float | None = None
    seed: int = 0
    eval_every: int = 100
    polish: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def geometric_schedule(start: float, end: float, t: float) -> float:
    return start * (end / start) ** t


def train_one(cfg: Config, task: CNFTask, train_idx: torch.Tensor, test_idx: torch.Tensor) -> dict:
    set_seed(cfg.seed)
    model_m = cfg.model_m or task.m
    model = SoftCNF(
        task.n,
        model_m,
        task.k,
        selection=cfg.selection,
        sign_mode=cfg.sign_mode,
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    X_train, y_train = task.X[train_idx], task.y[train_idx]
    X_test, y_test = task.X[test_idx], task.y[test_idx]

    history = []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        t = epoch / max(1, cfg.epochs - 1)
        tau_sel = geometric_schedule(cfg.tau_sel_start, cfg.tau_sel_end, t)
        tau_sign = geometric_schedule(cfg.tau_sign_start, cfg.tau_sign_end, t)
        or_tau = geometric_schedule(
            cfg.or_tau_start if cfg.or_tau_start is not None else cfg.or_tau,
            cfg.or_tau_end if cfg.or_tau_end is not None else cfg.or_tau,
            t,
        )
        and_tau = geometric_schedule(
            cfg.and_tau_start if cfg.and_tau_start is not None else cfg.and_tau,
            cfg.and_tau_end if cfg.and_tau_end is not None else cfg.and_tau,
            t,
        )

        model.train()
        formula, clause, g, p = model(
            X_train,
            tau_sel=tau_sel,
            tau_sign=tau_sign,
            hard=False,
            stochastic=True,
            clause_form=cfg.clause_form,
            or_tau=or_tau,
            or_blend=cfg.or_blend,
            and_form=cfg.and_form,
            and_tau=and_tau,
            and_blend=cfg.and_blend,
        )
        if cfg.loss == "margin":
            loss = cnf_loss(torch.log(clause.clamp_min(1e-6)), y_train, margin=cfg.margin)
        else:
            loss = bce_loss(formula, y_train)

        if cfg.lambda_card:
            loss = loss + cfg.lambda_card * ((g.sum(dim=1) - task.k) ** 2).mean()
        if cfg.lambda_bin:
            loss = loss + cfg.lambda_bin * (g * (1.0 - g)).mean()
        if cfg.lambda_div and model_m > 1:
            gn = g / (g.norm(dim=1, keepdim=True) + 1e-8)
            sim = gn @ gn.T
            off_diag = (sim.sum() - model_m) / (model_m * (model_m - 1))
            loss = loss + cfg.lambda_div * off_diag
        if cfg.lambda_excl:
            loss = loss + cfg.lambda_excl * exclusive_coverage_loss(clause, y_train)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            model.eval()
            with torch.no_grad():
                hard_formula, _, _, _ = model(
                    task.X,
                    tau_sel=cfg.tau_sel_end,
                    tau_sign=cfg.tau_sign_end,
                    hard=True,
                    stochastic=False,
                )
                train_m = classification_metrics(hard_formula[train_idx], y_train)
                test_m = classification_metrics(hard_formula[test_idx], y_test)
                history.append(
                    {
                        "epoch": epoch,
                        "loss": float(loss.detach()),
                        "train_bal_acc": train_m["bal_acc"],
                        "test_bal_acc": test_m["bal_acc"],
                    }
                )

    model.eval()
    with torch.no_grad():
        hard_formula, clause, g, p = model(
            task.X,
            tau_sel=cfg.tau_sel_end,
            tau_sign=cfg.tau_sign_end,
            hard=True,
            stochastic=False,
        )
    train_m = classification_metrics(hard_formula[train_idx], y_train)
    test_m = classification_metrics(hard_formula[test_idx], y_test)
    learned = model.hard_clauses()
    f_m = formula_metrics(learned, task.clauses, task.X, task.y)

    polished_m: dict[str, float] = {}
    polished_f: dict[str, float] = {}
    polished_seconds = 0.0
    if cfg.polish:
        t_polish = time.time()
        polished, polished_train_errors = local_search(
            learned, X_train, y_train, task.n, task.k
        )
        polished_seconds = time.time() - t_polish
        polished_formula = eval_formula(polished, task.X)
        polished_train = classification_metrics(polished_formula[train_idx], y_train)
        polished_test = classification_metrics(polished_formula[test_idx], y_test)
        polished_f_raw = formula_metrics(polished, task.clauses, task.X, task.y)
        polished_f = {f"polished_{key}": value for key, value in polished_f_raw.items()}
        polished_m = {
            "polished_train_acc": polished_train["acc"],
            "polished_test_acc": polished_test["acc"],
            "polished_train_bal_acc": polished_train["bal_acc"],
            "polished_test_bal_acc": polished_test["bal_acc"],
            "polished_train_f1": polished_train["f1"],
            "polished_test_f1": polished_test["f1"],
            "polished_train_errors": float(polished_train_errors),
            "polished_seconds": polished_seconds,
            "polished_clauses": [list(clause) for clause in polished],
        }

    return {
        "config": cfg.name,
        "seed": cfg.seed,
        "task_kind": cfg.task_kind,
        "n": task.n,
        "m": task.m,
        "model_m": model_m,
        "k": task.k,
        "train_frac": cfg.train_frac,
        "selection": cfg.selection,
        "sign_mode": cfg.sign_mode,
        "clause_form": cfg.clause_form,
        "and_form": cfg.and_form,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "target_pos_frac": task.pos_frac,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "train_acc": train_m["acc"],
        "test_acc": test_m["acc"],
        "train_bal_acc": train_m["bal_acc"],
        "test_bal_acc": test_m["bal_acc"],
        "train_f1": train_m["f1"],
        "test_f1": test_m["f1"],
        "test_tpr": test_m["tpr"],
        "test_tnr": test_m["tnr"],
        "final_loss": history[-1]["loss"] if history else float("nan"),
        **f_m,
        **polished_f,
        **polished_m,
        "seconds": time.time() - t0,
        "history": history,
        "learned_clauses": [list(clause) for clause in learned],
        "target_clauses": [list(clause) for clause in task.clauses],
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, n: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_mlp(cfg: Config, task: CNFTask, train_idx: torch.Tensor, test_idx: torch.Tensor) -> dict:
    set_seed(cfg.seed)
    model = MLP(task.n, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    X_train, y_train = task.X[train_idx], task.y[train_idx]
    X_test, y_test = task.X[test_idx], task.y[test_idx]
    pos_frac = y_train.mean().clamp(1e-4, 1 - 1e-4)
    weight = torch.where(y_train > 0.5, 0.5 / pos_frac, 0.5 / (1 - pos_frac))
    t0 = time.time()
    for _ in range(cfg.epochs):
        model.train()
        logits = model(X_train)
        loss = F.binary_cross_entropy_with_logits(logits, y_train, weight=weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        train_m = classification_metrics(torch.sigmoid(model(X_train)), y_train)
        test_m = classification_metrics(torch.sigmoid(model(X_test)), y_test)
    return {
        "config": cfg.name + "_mlp",
        "seed": cfg.seed,
        "task_kind": cfg.task_kind,
        "n": task.n,
        "m": task.m,
        "model_m": 0,
        "k": task.k,
        "train_frac": cfg.train_frac,
        "selection": "mlp",
        "sign_mode": "mlp",
        "epochs": cfg.epochs,
        "lr": 0.01,
        "target_pos_frac": task.pos_frac,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "train_acc": train_m["acc"],
        "test_acc": test_m["acc"],
        "train_bal_acc": train_m["bal_acc"],
        "test_bal_acc": test_m["bal_acc"],
        "train_f1": train_m["f1"],
        "test_f1": test_m["f1"],
        "test_tpr": test_m["tpr"],
        "test_tnr": test_m["tnr"],
        "exact_formula": 0.0,
        "equivalent": 0.0,
        "clause_precision": 0.0,
        "clause_recall": 0.0,
        "num_unique_learned": 0.0,
        "num_unique_target": float(len(set(canonical_formula(task.clauses)))),
        "seconds": time.time() - t0,
        "history": [],
    }


def random_cnf_baseline(task: CNFTask, test_idx: torch.Tensor, seeds: Sequence[int] = tuple(range(20))) -> dict:
    X_test, y_test = task.X[test_idx], task.y[test_idx]
    accs = []
    bals = []
    for seed in seeds:
        rng = random.Random(10_000 + seed)
        clauses = random_formula(task.n, task.m, task.k, rng)
        pred = eval_formula(clauses, X_test)
        m = classification_metrics(pred, y_test)
        accs.append(m["acc"])
        bals.append(m["bal_acc"])
    return {
        "config": "random_cnf",
        "n": task.n,
        "m": task.m,
        "model_m": task.m,
        "k": task.k,
        "train_frac": 0.0,
        "selection": "random",
        "sign_mode": "random",
        "test_acc": float(sum(accs) / len(accs)),
        "test_bal_acc": float(sum(bals) / len(bals)),
        "target_pos_frac": task.pos_frac,
        "test_size": int(len(test_idx)),
    }


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------


def suite_sanity() -> list[Config]:
    return [
        Config("sanity_topk", n=6, m=8, k=3, epochs=1000, selection="topk", seed=0),
        Config("sanity_dense", n=6, m=8, k=3, epochs=1000, selection="dense", seed=0),
    ]


def suite_main() -> list[Config]:
    configs = []
    for n, m in [(8, 12), (8, 16), (8, 20)]:
        for train_frac in [1.0, 0.5]:
            for selection in ["topk", "dense", "gumbel"]:
                for seed in range(5):
                    configs.append(
                        Config(
                            f"n{n}_m{m}_tf{train_frac}_{selection}",
                            n=n,
                            m=m,
                            k=3,
                            train_frac=train_frac,
                            selection=selection,
                            sign_mode="soft",
                            epochs=2000,
                            lr=0.03,
                            seed=seed,
                        )
                    )
    return configs


def suite_ablation() -> list[Config]:
    configs = []
    # clause width
    for k in [1, 2, 3, 4]:
        for seed in range(5):
            configs.append(
                Config(f"width_k{k}", n=8, m=16, k=k, train_frac=1.0, selection="topk", epochs=1500, seed=seed)
            )
    # number of model clauses (over/under-parameterisation), fixed target
    for m_model in [4, 8, 12, 16, 24, 32]:
        for seed in range(5):
            configs.append(
                Config(
                    f"mclauses_{m_model}",
                    n=8,
                    m=8,
                    model_m=m_model,
                    k=3,
                    train_frac=1.0,
                    selection="topk",
                    epochs=1500,
                    seed=seed,
                )
            )
    return configs


def suite_regularisation() -> list[Config]:
    configs = []
    for lambda_div in [0.0, 0.01, 0.05, 0.1]:
        for seed in range(5):
            configs.append(
                Config(
                    f"div_{lambda_div}",
                    n=8,
                    m=16,
                    k=3,
                    train_frac=1.0,
                    selection="dense",
                    lambda_div=lambda_div,
                    lambda_card=0.1,
                    lambda_bin=0.001,
                    epochs=2000,
                    seed=seed,
                )
            )
    return configs


def build_task(cfg: Config) -> CNFTask:
    seed = 1234 + cfg.n * 100 + cfg.m
    if cfg.task_kind == "3sat":
        return make_task(cfg.n, cfg.m, cfg.k, seed=seed)
    return make_boolean_task(cfg.n, cfg.task_kind, seed=seed, k=cfg.k)


def suite_boolean() -> list[Config]:
    """Probe whether one soft-CNF layer can fit non-CNF Boolean functions."""
    configs = []
    specs = [
        ("parity", 6, 6, 64),
        ("random", 6, 6, 64),
        ("majority", 6, 4, 32),
        ("multiplexer", 6, 6, 64),
    ]
    for kind, n, k, m_model in specs:
        for and_form, and_tau in [
            ("product", 0.1),
            ("geomean", 0.1),
            ("softmin", 0.2),
            ("product_mean", 0.5),
        ]:
            for seed in range(3):
                configs.append(
                    Config(
                        f"{kind}_{and_form}",
                        n=n,
                        m=0,
                        model_m=m_model,
                        k=k,
                        task_kind=kind,
                        train_frac=1.0,
                        selection="topk",
                        sign_mode="soft",
                        loss="bce",
                        and_form=and_form,
                        and_tau=and_tau,
                        epochs=3000,
                        seed=seed,
                    )
                )
    return configs


SUITES = {
    "sanity": suite_sanity,
    "main": suite_main,
    "ablation": suite_ablation,
    "regularisation": suite_regularisation,
    "boolean": suite_boolean,
}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarise(rows: list[dict]) -> str:
    """A compact text table grouped by config."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["config"], []).append(row)

    header = (
        f"{'config':28s} {'n':>2s} {'m':>3s} {'mm':>3s} {'tf':>4s} {'sel':>7s} "
        f"{'bal_acc':>8s} {'±':>6s} {'test_acc':>8s} {'exact':>6s} {'equiv':>6s} "
        f"{'cl_rec':>6s} {'pol_bal':>8s} {'pol_eq':>6s} {'pol_sec':>7s} {'sec':>6s}"
    )
    lines = [header, "-" * len(header)]
    for name, group in sorted(groups.items()):
        def mean(key: str) -> float:
            return sum(float(r.get(key, 0.0)) for r in group) / len(group)

        def std(key: str) -> float:
            mu = mean(key)
            return math.sqrt(sum((float(r.get(key, 0.0)) - mu) ** 2 for r in group) / len(group))

        first = group[0]
        has_polish = any("polished_test_bal_acc" in r for r in group)
        lines.append(
            f"{name:28s} {first['n']:2d} {first['m']:3d} {first.get('model_m', first['m']):3d} "
            f"{first['train_frac']:4.1f} {first['selection']:>7s} "
            f"{mean('test_bal_acc'):8.3f} {std('test_bal_acc'):6.3f} "
            f"{mean('test_acc'):8.3f} {mean('exact_formula'):6.2f} {mean('equivalent'):6.2f} "
            f"{mean('clause_recall'):6.2f} "
            f"{(mean('polished_test_bal_acc') if has_polish else float('nan')):8.3f} "
            f"{(mean('polished_equivalent') if has_polish else float('nan')):6.2f} "
            f"{(mean('polished_seconds') if has_polish else float('nan')):7.3f} "
            f"{mean('seconds'):6.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=sorted(SUITES), default="sanity")
    parser.add_argument("--out", default="experiments/soft_cnf/results.jsonl")
    parser.add_argument("--summary", default="experiments/soft_cnf/summary.txt")
    parser.add_argument("--seeds", type=int, default=None, help="limit the number of seeds per config")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs")
    parser.add_argument("--baselines", action="store_true", help="also train the MLP baseline")
    args = parser.parse_args()

    configs = SUITES[args.suite]()
    if args.epochs is not None:
        configs = [Config(**{**asdict(c), "epochs": args.epochs}) for c in configs]
    if args.seeds is not None:
        seen: dict[str, int] = {}
        limited = []
        for c in configs:
            seen.setdefault(c.name, 0)
            if seen[c.name] < args.seeds:
                limited.append(c)
                seen[c.name] += 1
        configs = limited

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows: list[dict] = []
    t0 = time.time()
    for i, cfg in enumerate(configs):
        # Same task for every seed/config with the same (n, m, k): the planted
        # formula is part of the problem, not a random nuisance.
        task = build_task(cfg)
        train_idx, test_idx = stratified_split(task, cfg.train_frac, seed=cfg.seed)
        row = train_one(cfg, task, train_idx, test_idx)
        rows.append(row)
        print(
            f"[{i + 1}/{len(configs)}] {cfg.name} seed={cfg.seed} "
            f"test_bal_acc={row['test_bal_acc']:.3f} exact={row['exact_formula']:.0f} "
            f"equiv={row['equivalent']:.0f} ({row['seconds']:.1f}s)",
            flush=True,
        )
        if args.baselines:
            mlp_row = train_mlp(cfg, task, train_idx, test_idx)
            rows.append(mlp_row)
            print(
                f"    mlp test_bal_acc={mlp_row['test_bal_acc']:.3f}",
                flush=True,
            )

    # One random-CNF baseline per distinct planted 3-SAT task.
    tasks_done = set()
    for cfg in configs:
        if cfg.task_kind != "3sat" or cfg.m <= 0:
            continue
        key = (cfg.task_kind, cfg.n, cfg.m, cfg.k)
        if key in tasks_done:
            continue
        tasks_done.add(key)
        task = build_task(cfg)
        _, test_idx = stratified_split(task, cfg.train_frac, seed=cfg.seed)
        rows.append(random_cnf_baseline(task, test_idx))

    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = summarise(rows)
    with open(args.summary, "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)
    print(f"\nwrote {args.out} and {args.summary} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
