#!/usr/bin/env python3
"""Colab-side driver for the soft-CNF experiments.

Run with PART=main|boolean|ensemble.  Results are appended to
/content/results.jsonl so a timeout still leaves usable partial data.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, "/content")
import torch

import soft_cnf as s


RESULTS = "/content/results.jsonl"


def append(row: dict) -> None:
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")


def run_configs(configs, seeds, rows, mlp_seeds=()):
    for cfg in configs:
        for seed in seeds:
            c = s.Config(**{**cfg.__dict__, "seed": seed})
            task = s.build_task(c)
            tr, te = s.stratified_split(task, c.train_frac, seed=seed)
            t0 = time.time()
            row = s.train_one(c, task, tr, te)
            rows.append(row)
            append(row)
            print(
                f"{c.name:42s} seed={seed} bal={row['test_bal_acc']:.3f} "
                f"eq={row['equivalent']:.0f} pol_bal={row.get('polished_test_bal_acc', float('nan')):.3f} "
                f"pol_eq={row.get('polished_equivalent', float('nan')):.0f} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
            if seed in mlp_seeds:
                mlp = s.train_mlp(c, task, tr, te)
                rows.append(mlp)
                append(mlp)
                print(f"    mlp bal={mlp['test_bal_acc']:.3f}", flush=True)
        if cfg.task_kind == "3sat" and cfg.m > 0:
            task = s.build_task(cfg)
            _, test_idx = s.stratified_split(task, cfg.train_frac, seed=0)
            base = s.random_cnf_baseline(task, test_idx)
            append(base)


def part_main():
    configs = []
    for n, m, model_m in [(6, 8, 8), (6, 8, 16), (8, 12, 12), (8, 12, 16), (8, 16, 16)]:
        for train_frac in [1.0, 0.5]:
            for and_form in ["product", "geomean", "softmin", "product_mean"]:
                configs.append(
                    s.Config(
                        f"n{n}_m{m}_mm{model_m}_tf{train_frac}_{and_form}",
                        n=n,
                        m=m,
                        model_m=model_m,
                        k=3,
                        train_frac=train_frac,
                        selection="topk",
                        sign_mode="soft",
                        loss="bce",
                        clause_form="product",
                        and_form=and_form,
                        and_tau=0.2,
                        and_blend=0.5,
                        epochs=2000,
                        lr=0.03,
                        polish=True,
                    )
                )
    rows = []
    run_configs(configs, seeds=range(3), rows=rows, mlp_seeds=(0,))

    # Corrected width sweep: the model width is cfg.k, the target has no
    # intrinsic width.  Parity needs width n; narrower clauses should fail.
    width_configs = []
    for k in [2, 3, 4, 5, 6]:
        width_configs.append(
            s.Config(
                f"parity_width_k{k}",
                n=6,
                m=0,
                model_m=64,
                k=k,
                task_kind="parity",
                train_frac=1.0,
                selection="topk",
                sign_mode="soft",
                loss="bce",
                clause_form="product",
                and_form="product_mean",
                and_blend=0.5,
                epochs=1000,
                lr=0.03,
                polish=True,
            )
        )
    run_configs(width_configs, seeds=range(3), rows=rows)

    # Capacity sweep for parity: minimal CNF is 32 clauses at width 6.
    capacity_configs = []
    for model_m in [8, 16, 24, 32, 40, 48, 64]:
        capacity_configs.append(
            s.Config(
                f"parity_capacity_mm{model_m}",
                n=6,
                m=0,
                model_m=model_m,
                k=6,
                task_kind="parity",
                train_frac=1.0,
                selection="topk",
                sign_mode="soft",
                loss="bce",
                clause_form="product",
                and_form="product_mean",
                and_blend=0.5,
                epochs=1000,
                lr=0.03,
                polish=True,
            )
        )
    run_configs(capacity_configs, seeds=range(3), rows=rows)

    print(f"main part done: {len(rows)} rows", flush=True)


def part_boolean():
    specs = [
        ("parity", 6, 6, 64),
        ("random", 6, 6, 64),
        ("majority", 6, 4, 32),
        ("multiplexer", 6, 6, 64),
    ]
    configs = []
    for kind, n, k, model_m in specs:
        for and_form in ["product", "geomean", "softmin", "product_mean"]:
            configs.append(
                s.Config(
                    f"{kind}_and{and_form}",
                    n=n,
                    m=0,
                    model_m=model_m,
                    k=k,
                    task_kind=kind,
                    train_frac=1.0,
                    selection="topk",
                    sign_mode="soft",
                    loss="bce",
                    clause_form="product",
                    and_form=and_form,
                    and_tau=0.2,
                    and_blend=0.5,
                    epochs=3000,
                    lr=0.03,
                    polish=True,
                )
            )
    rows = []
    run_configs(configs, seeds=range(3), rows=rows)
    print(f"boolean part done: {len(rows)} rows", flush=True)


def part_ensemble():
    specs = [
        ("n6_m8_mm16", dict(n=6, m=8, model_m=16, k=3, train_frac=1.0)),
        ("n8_m12_mm16", dict(n=8, m=12, model_m=16, k=3, train_frac=1.0)),
        ("n8_m12_mm16_tf0.5", dict(n=8, m=12, model_m=16, k=3, train_frac=0.5)),
    ]
    out = {}
    for name, spec in specs:
        base = s.Config(
            name,
            selection="topk",
            sign_mode="soft",
            loss="bce",
            clause_form="product",
            and_form="product_mean",
            and_blend=0.5,
            epochs=2000,
            lr=0.03,
            polish=False,
            **spec,
        )
        task = s.build_task(base)
        train_idx, test_idx = s.stratified_split(task, base.train_frac, seed=0)
        X_train, y_train = task.X[train_idx], task.y[train_idx]
        X_test, y_test = task.X[test_idx], task.y[test_idx]
        train_preds, test_preds, members = [], [], []
        for seed in range(15):
            c = s.Config(**{**base.__dict__, "seed": seed, "name": f"{name}_m{seed}"})
            row = s.train_one(c, task, train_idx, test_idx)
            members.append(row)
            learned = [tuple(map(tuple, clause)) for clause in row["learned_clauses"]]
            train_preds.append(s.eval_formula(learned, X_train))
            test_preds.append(s.eval_formula(learned, X_test))
            print(f"{name} member {seed}: bal={row['test_bal_acc']:.3f}", flush=True)
        train_preds = torch.stack(train_preds)
        test_preds = torch.stack(test_preds)
        results = []
        for members_k in range(1, 16):
            train_vote = (train_preds[:members_k].mean(dim=0) > 0.5).float()
            test_vote = (test_preds[:members_k].mean(dim=0) > 0.5).float()
            train_m = s.classification_metrics(train_vote, y_train)
            test_m = s.classification_metrics(test_vote, y_test)
            unanimity = float(
                (test_preds[:members_k].min(dim=0).values == test_preds[:members_k].max(dim=0).values)
                .float()
                .mean()
            )
            results.append(
                {
                    "members": members_k,
                    "train_bal_acc": train_m["bal_acc"],
                    "test_bal_acc": test_m["bal_acc"],
                    "test_acc": test_m["acc"],
                    "unanimity": unanimity,
                    "mean_member_bal_acc": sum(r["test_bal_acc"] for r in members[:members_k]) / members_k,
                }
            )
            print(
                f"{name} vote {members_k:2d}: bal={test_m['bal_acc']:.3f} "
                f"unanimity={unanimity:.3f}",
                flush=True,
            )
        out[name] = {"config": base.__dict__, "results": results, "members": members}
    with open("/content/ensemble.json", "w") as f:
        json.dump(out, f, indent=2)
    print("ensemble part done", flush=True)


if __name__ == "__main__":
    part = os.environ.get("PART", "main")
    if part == "main":
        part_main()
    elif part == "boolean":
        part_boolean()
    elif part == "ensemble":
        part_ensemble()
    else:
        raise SystemExit(f"unknown PART={part}")
