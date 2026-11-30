#!/usr/bin/env python3
"""Train several soft-CNF models and majority-vote their hard outputs.

This mirrors the "multiple outputs per digit, then vote" idea: each member is
an independent soft-CNF classifier, and the ensemble is the vote.  It is also
a cheap variance-reduction trick because the single-model objective has many
local minima (clause permutation symmetry).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import soft_cnf as s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--m", type=int, default=8, help="target 3-SAT clauses (0 for non-CNF tasks)")
    parser.add_argument("--model-m", type=int, default=16)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--task-kind", default="3sat", choices=["3sat", "random", "parity", "majority", "multiplexer"])
    parser.add_argument("--train-frac", type=float, default=1.0)
    parser.add_argument("--members", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--selection", default="topk", choices=["topk", "gumbel", "dense"])
    parser.add_argument("--clause-form", default="product", choices=["product", "softmin_neg", "softmax", "max", "sum", "product_mean", "logsumexp"])
    parser.add_argument("--and-form", default="product", choices=["product", "geomean", "softmin", "mean", "blend", "product_mean"])
    parser.add_argument("--and-tau", type=float, default=0.2)
    parser.add_argument("--and-blend", type=float, default=0.5)
    parser.add_argument("--or-blend", type=float, default=0.5)
    parser.add_argument("--out", default="experiments/soft_cnf/ensemble.json")
    args = parser.parse_args()

    base = s.Config(
        "ensemble_member",
        n=args.n,
        m=args.m,
        model_m=args.model_m,
        k=args.k,
        task_kind=args.task_kind,
        train_frac=args.train_frac,
        epochs=args.epochs,
        selection=args.selection,
        sign_mode="soft",
        loss="bce",
        clause_form=args.clause_form,
        and_form=args.and_form,
        and_tau=args.and_tau,
        and_blend=args.and_blend,
        or_blend=args.or_blend,
    )
    task = s.build_task(base)
    train_idx, test_idx = s.stratified_split(task, base.train_frac, seed=0)
    X_train, y_train = task.X[train_idx], task.y[train_idx]
    X_test, y_test = task.X[test_idx], task.y[test_idx]

    member_rows = []
    train_preds = []
    test_preds = []
    for seed in range(args.members):
        cfg = s.Config(**{**base.__dict__, "seed": seed, "name": f"member_{seed}"})
        row = s.train_one(cfg, task, train_idx, test_idx)
        member_rows.append(row)
        learned = [tuple(map(tuple, clause)) for clause in row["learned_clauses"]]
        train_preds.append(s.eval_formula(learned, X_train))
        test_preds.append(s.eval_formula(learned, X_test))
        print(
            f"member {seed:2d}: train_bal={row['train_bal_acc']:.3f} "
            f"test_bal={row['test_bal_acc']:.3f} equiv={row['equivalent']:.0f}",
            flush=True,
        )

    train_preds = torch.stack(train_preds)
    test_preds = torch.stack(test_preds)
    results = []
    for members in range(1, args.members + 1):
        train_vote = (train_preds[:members].mean(dim=0) > 0.5).float()
        test_vote = (test_preds[:members].mean(dim=0) > 0.5).float()
        train_m = s.classification_metrics(train_vote, y_train)
        test_m = s.classification_metrics(test_vote, y_test)
        unanimity = float((test_preds[:members].min(dim=0).values == test_preds[:members].max(dim=0).values).float().mean())
        any_correct = float(((test_preds[:members] > 0.5) == (y_test > 0.5).unsqueeze(0)).any(dim=0).float().mean())
        results.append(
            {
                "members": members,
                "train_bal_acc": train_m["bal_acc"],
                "test_bal_acc": test_m["bal_acc"],
                "test_acc": test_m["acc"],
                "test_f1": test_m["f1"],
                "test_tpr": test_m["tpr"],
                "test_tnr": test_m["tnr"],
                "unanimity": unanimity,
                "any_member_correct": any_correct,
                "mean_member_bal_acc": sum(r["test_bal_acc"] for r in member_rows[:members]) / members,
            }
        )
        print(
            f"vote {members:2d}: train_bal={train_m['bal_acc']:.3f} "
            f"test_bal={test_m['bal_acc']:.3f} acc={test_m['acc']:.3f} "
            f"unanimity={unanimity:.3f} any_correct={any_correct:.3f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": base.__dict__, "results": results, "members": member_rows}, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
