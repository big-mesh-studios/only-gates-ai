#!/usr/bin/env python3
"""Build the compact Markdown tables used in REPORT.md from JSONL results."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict


def load(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


def infer_kind(row):
    if "task_kind" in row:
        return row["task_kind"]
    name = row["config"]
    for kind in ["parity", "random", "majority", "multiplexer"]:
        if name.startswith(kind):
            return kind
    return "3sat"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    rows = load(args.files)

    # ---- main planted 3-SAT table ----
    print("### Main planted 3-SAT\n")
    print("| n | target m | model m | tf | MLP | product | geomean | softmin | product_mean |")
    print("|---|---:|---:|---:|---:|---|---|---|---|")
    groups = defaultdict(list)
    mlp = defaultdict(list)
    for r in rows:
        if r["config"] == "random_cnf":
            continue
        if infer_kind(r) != "3sat" or r["config"].startswith("parity_"):
            continue
        if "mlp" in r["config"]:
            mlp[(r["n"], r["m"], r["train_frac"])].append(r["test_bal_acc"])
            continue
        groups[(r["n"], r["m"], r["model_m"], r["train_frac"])].append(r)

    for key in sorted(groups):
        n, m, mm, tf = key
        g = groups[key]
        forms = defaultdict(list)
        for r in g:
            forms[r.get("and_form", "?")].append(r)

        def cell(form):
            rs = forms.get(form, [])
            if not rs:
                return "-"
            bal = mean([r["test_bal_acc"] for r in rs])
            pol = mean([r.get("polished_test_bal_acc", r["test_bal_acc"]) for r in rs])
            eq = mean([r.get("polished_equivalent", 0.0) for r in rs])
            return f"{bal:.3f} / {pol:.3f} ({eq:.0%})"

        mlp_bal = mean(mlp.get((n, m, tf), []))
        print(
            f"| {n} | {m} | {mm} | {tf:.1f} | {mlp_bal:.3f} | "
            + " | ".join(cell(f) for f in ["product", "geomean", "softmin", "product_mean"])
            + " |"
        )
    print("\nCells are `neural bal / polished bal (polished exact-equivalence rate)`.\n")

    # ---- boolean table ----
    print("### Boolean targets\n")
    print("| task | AND | bal | eq | polished bal | polished eq |")
    print("|---|---|---:|---:|---:|---:|")
    bgroups = defaultdict(list)
    for r in rows:
        if r["config"] == "random_cnf":
            continue
        kind = infer_kind(r)
        if kind == "3sat" or r["config"].startswith("parity_width") or r["config"].startswith("parity_capacity"):
            continue
        bgroups[(kind, r.get("and_form", "?"))].append(r)
    for key in sorted(bgroups):
        kind, form = key
        g = bgroups[key]
        print(
            f"| {kind} | {form} | {mean([r['test_bal_acc'] for r in g]):.3f} | "
            f"{mean([r.get('equivalent', 0.0) for r in g]):.0%} | "
            f"{mean([r.get('polished_test_bal_acc', r['test_bal_acc']) for r in g]):.3f} | "
            f"{mean([r.get('polished_equivalent', 0.0) for r in g]):.0%} |"
        )
    print()

    # ---- width ----
    print("### Parity width\n")
    print("| k | bal | eq | polished bal | polished eq |")
    print("|---:|---:|---:|---:|---:|")
    wgroups = defaultdict(list)
    for r in rows:
        if r["config"].startswith("parity_width"):
            wgroups[r["k"]].append(r)
    for k in sorted(wgroups):
        g = wgroups[k]
        print(
            f"| {k} | {mean([r['test_bal_acc'] for r in g]):.3f} | "
            f"{mean([r.get('equivalent', 0.0) for r in g]):.0%} | "
            f"{mean([r.get('polished_test_bal_acc', r['test_bal_acc']) for r in g]):.3f} | "
            f"{mean([r.get('polished_equivalent', 0.0) for r in g]):.0%} |"
        )
    print()

    # ---- capacity ----
    print("### Parity capacity\n")
    print("| model m | bal | eq | polished bal | polished eq |")
    print("|---:|---:|---:|---:|---:|")
    cgroups = defaultdict(list)
    for r in rows:
        if r["config"].startswith("parity_capacity"):
            cgroups[r["model_m"]].append(r)
    for mm in sorted(cgroups):
        g = cgroups[mm]
        print(
            f"| {mm} | {mean([r['test_bal_acc'] for r in g]):.3f} | "
            f"{mean([r.get('equivalent', 0.0) for r in g]):.0%} | "
            f"{mean([r.get('polished_test_bal_acc', r['test_bal_acc']) for r in g]):.3f} | "
            f"{mean([r.get('polished_equivalent', 0.0) for r in g]):.0%} |"
        )


if __name__ == "__main__":
    main()
