#!/usr/bin/env python3
"""Quick CPU-vs-GPU timing for the soft-CNF layer (Colab T4)."""

import sys
import time

sys.path.insert(0, "/content")
import torch

import soft_cnf as s


def bench(device, n, m, model_m, k, kind, steps):
    cfg = s.Config(
        "bench",
        n=n,
        m=m,
        model_m=model_m,
        k=k,
        task_kind=kind,
        epochs=steps,
        selection="topk",
        sign_mode="soft",
        loss="bce",
        clause_form="product",
        and_form="product_mean",
        and_blend=0.5,
    )
    task = s.build_task(cfg)
    X = task.X.to(device)
    y = task.y.to(device)
    model = s.SoftCNF(task.n, model_m, task.k, selection="topk", sign_mode="soft").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        formula, clause, g, p = model(
            X,
            tau_sel=1.0,
            tau_sign=1.0,
            hard=False,
            stochastic=False,
            clause_form="product",
            and_form="product_mean",
            and_blend=0.5,
        )
        loss = s.bce_loss(formula, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


def main():
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
    cases = [
        ("n6_m8", 6, 8, 16, 3, "3sat", 2000),
        ("n10_random", 10, 0, 64, 10, "random", 1000),
        ("n12_random", 12, 0, 128, 12, "random", 500),
    ]
    for name, n, m, model_m, k, kind, steps in cases:
        cpu = bench(torch.device("cpu"), n, m, model_m, k, kind, steps)
        print(f"{name:12s} steps={steps:5d} cpu={cpu:.2f}s", flush=True)
        if torch.cuda.is_available():
            gpu = bench(torch.device("cuda"), n, m, model_m, k, kind, steps)
            print(f"{name:12s} steps={steps:5d} gpu={gpu:.2f}s speedup={cpu / gpu:.2f}x", flush=True)


if __name__ == "__main__":
    main()
