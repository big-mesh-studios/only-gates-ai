#!/usr/bin/env python3
"""Aggregate soft-CNF JSONL result files into a Markdown table."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def std(values):
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / len(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--contains", default=None, help="only config names containing this substring")
    parser.add_argument("--sort", default="config")
    args = parser.parse_args()

    groups = defaultdict(list)
    for path in args.files:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if args.contains and args.contains not in row.get("config", ""):
                    continue
                groups[row.get("config", "?")].append(row)

    header = (
        "| config | kind | n | m | mm | tf | AND | seeds | bal | ± | pol_bal | pol_eq | eq | sec |\n"
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    print(header)
    names = sorted(groups)
    for name in names:
        rows = groups[name]
        first = rows[0]
        bals = [float(r.get("test_bal_acc", 0.0)) for r in rows]
        pol = [float(r.get("polished_test_bal_acc", float("nan"))) for r in rows]
        pol = [v for v in pol if not math.isnan(v)]
        pol_eq = [float(r.get("polished_equivalent", 0.0)) for r in rows]
        eq = [float(r.get("equivalent", 0.0)) for r in rows]
        secs = [float(r.get("seconds", 0.0)) for r in rows]
        kind = first.get("task_kind", "-")
        tf = first.get("train_frac", 0.0)
        print(
            f"| {name} | {kind} | {first.get('n', 0)} | {first.get('m', 0)} | "
            f"{first.get('model_m', 0)} | {tf:.1f} | {first.get('and_form', '-')} | {len(rows)} | "
            f"{mean(bals):.3f} | {std(bals):.3f} | "
            f"{mean(pol) if pol else float('nan'):.3f} | "
            f"{mean(pol_eq):.2f} | {mean(eq):.2f} | {mean(secs):.1f} |"
        )


if __name__ == "__main__":
    main()
