#!/usr/bin/env python3
"""CNF field as a decoder on frozen latent codes.

Stage 1 trains a small MLP autoencoder (a strong encoder plus a shared MLP
decoder) on class-conditional 14x14 MNIST.  Stage 2 freezes the encoder and
trains a decoder -- a CNF field or a control MLP -- to map the frozen
(code, class) vector back to the image.  Stage 3 samples codes from a simple
prior and decodes them.

The point is to isolate the CNF's decoding ability from the encoder/decoder
co-adaptation that made the end-to-end autoencoder collapse.  If the CNF can
decode a good code, then it is a viable latent decoder for a diffusion or GAN
prior; if it cannot, the bottleneck is the CNF mapping itself.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")

import cnf_generate as g


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=14)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--train", type=int, default=10000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--ae-epochs", type=int, default=20)
    p.add_argument("--decoder-epochs", type=int, default=40)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--decoder-lr", type=float, default=1e-2)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--mode", choices=["ae", "both"], default="ae")
    p.add_argument("--cnf-m", type=int, default=32)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--logic", default="cnf", choices=["cnf", "dnf"])
    p.add_argument("--selection", default="topk", choices=["topk", "dense"])
    p.add_argument("--or-form", default="product", choices=["product", "sum", "max", "min", "product_mean"])
    p.add_argument("--and-form", default="geomean", choices=["geomean", "product_mean", "mean", "product"])
    p.add_argument("--forest", type=int, default=1)
    p.add_argument("--binary-codes", action="store_true", help="use hard Bernoulli latents with STE")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--samples-per-class", type=int, default=10)
    p.add_argument("--judge-epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="latent")
    p.add_argument("--out", default="experiments/soft_cnf/latent_results.jsonl")
    p.add_argument("--samples-dir", default="experiments/soft_cnf/samples")
    return p.parse_args()


def train_ae(enc, dec, train_x, train_y, args, device):
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.ae_lr)
    for epoch in range(args.ae_epochs):
        perm = torch.randperm(len(train_x), device=device)
        total = 0.0
        for start in range(0, len(train_x), args.batch):
            idx = perm[start : start + args.batch]
            x, y = train_x[idx], train_y[idx]
            q = torch.sigmoid(enc(x))
            if args.binary_codes:
                q_hard = torch.bernoulli(q)
                q = q_hard + q - q.detach()
            u = torch.cat([q, F.one_hot(y, g.CLASSES).float()], dim=1)
            p = dec(u)
            loss = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        print(f"  ae epoch {epoch + 1:3d}/{args.ae_epochs}: bce {total / max(1, len(train_x) // args.batch):.4f}", flush=True)
    return enc, dec


@torch.no_grad()
def encode(enc, x, binary=False):
    q = torch.sigmoid(enc(x))
    return (q > 0.5).float() if binary else q


@torch.no_grad()
def eval_decoder(dec, codes, labels, x, judge, args, name, hard=True):
    u = torch.cat([codes, F.one_hot(labels, g.CLASSES).float()], dim=1)
    p = dec(u, tau_sel=0.1, tau_sign=0.3, hard=hard)
    recon = (p > 0.5).float()
    iou = float(g.iou(recon, x).mean())
    judge_acc = g.judge_accuracy(judge, recon, labels)
    ink = float(recon.mean())
    print(
        f"  {name} ({'hard' if hard else 'soft'}): recon IoU {iou:.3f} "
        f"judge {judge_acc * 100:.2f}% ink {ink:.3f}",
        flush=True,
    )
    return iou, judge_acc, recon


def train_decoder(dec, codes, labels, x, args, device):
    opt = torch.optim.Adam(dec.parameters(), lr=args.decoder_lr)
    n = len(x)
    steps_per_epoch = max(1, n // args.batch)
    total_steps = args.decoder_epochs * steps_per_epoch
    step = 0
    t0 = time.time()
    for epoch in range(args.decoder_epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, args.batch):
            idx = perm[start : start + args.batch]
            t = step / max(1, total_steps - 1)
            tau_sel = g.geometric(1.0, 0.1, t)
            tau_sign = g.geometric(1.0, 0.3, t)
            u = torch.cat([codes[idx], F.one_hot(labels[idx], g.CLASSES).float()], dim=1)
            p = dec(u, tau_sel=tau_sel, tau_sign=tau_sign, hard=False)
            loss = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), x[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            step += 1
        print(
            f"  decoder epoch {epoch + 1:3d}/{args.decoder_epochs}: bce {total / steps_per_epoch:.4f} "
            f"tau_sel {tau_sel:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    return dec


@torch.no_grad()
def sample_priors(dec, codes_train, codes_test, test_y, judge, args, device, tag, samples_dir):
    labels = torch.arange(g.CLASSES, device=device).repeat_interleave(args.samples_per_class)
    q_mean = codes_train.mean(0)
    q_std = codes_train.std(0).clamp_min(1e-3)
    priors = {}
    priors["gaussian"] = (q_mean + q_std * torch.randn(len(labels), args.latent, device=device)).clamp(0, 1)
    priors["bernoulli"] = torch.bernoulli(q_mean.expand(len(labels), -1))
    # Aggregate posterior: a random real code, which tests decoder coverage
    # rather than the quality of a prior.
    idx = torch.randint(0, len(codes_test), (len(labels),), device=device)
    priors["aggregate"] = codes_test[idx]

    rows = {}
    for name, q in priors.items():
        u = torch.cat([q, F.one_hot(labels, g.CLASSES).float()], dim=1)
        for hard in (True, False):
            p = dec(u, tau_sel=0.1, tau_sign=0.3, hard=hard)
            samples = (p > 0.5).float()
            judge_acc = g.judge_accuracy(judge, samples, labels)
            ink = float(samples.mean())
            div = float(
                sum(g.pairwise_iou(samples[labels == c]) for c in range(g.CLASSES))
                / g.CLASSES
            )
            key = f"{name}_{'hard' if hard else 'soft'}"
            rows[key] = dict(judge=judge_acc, ink=ink, diversity=div)
            print(
                f"  prior {key:18s}: judge {judge_acc * 100:5.2f}% ink {ink:.3f} div {div:.3f}",
                flush=True,
            )
            g.save_grid(
                os.path.join(samples_dir, f"{tag}_{key}.png"),
                samples,
                g.CLASSES,
                args.samples_per_class,
                args.size,
            )
    return rows


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_latent.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pixels = args.size * args.size

    (train_x, train_y), (test_x, test_y) = g.load_mnist(args.size, args.train, args.test)
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)

    judge_path = os.path.join(args.samples_dir, f"judge_{args.size}_{args.train}_{args.seed}.pt")
    if os.path.exists(judge_path):
        judge = g.Judge(args.size).to(device)
        judge.load_state_dict(torch.load(judge_path, map_location=device))
        judge.eval()
    else:
        judge = g.train_judge(train_x, train_y, test_x, test_y, args.size, device, args.judge_epochs)
        torch.save(judge.state_dict(), judge_path)

    # ---- stage 1: strong MLP autoencoder --------------------------------
    inputs = args.latent + g.CLASSES
    enc = g.Encoder(args.size, args.latent).to(device)
    ae_dec = g.SharedMLP(pixels, inputs, args.hidden).to(device)
    cache = os.path.join(
        args.samples_dir,
        f"ae_{args.size}_{args.latent}_{args.train}_{args.ae_epochs}_{args.ae_lr}_{args.hidden}_{args.binary_codes}.pt",
    )
    if os.path.exists(cache):
        blob = torch.load(cache, map_location=device)
        enc.load_state_dict(blob["enc"])
        ae_dec.load_state_dict(blob["dec"])
        train_codes = blob["train_codes"].to(device)
        test_codes = blob["test_codes"].to(device)
        print(f"loaded cached autoencoder from {cache}", flush=True)
    else:
        print(f"ae: enc {sum(p.numel() for p in enc.parameters()):,} dec {sum(p.numel() for p in ae_dec.parameters()):,}", flush=True)
        train_ae(enc, ae_dec, train_x, train_y, args, device)
        train_codes = encode(enc, train_x, args.binary_codes)
        test_codes = encode(enc, test_x, args.binary_codes)
        torch.save(
            dict(
                enc=enc.state_dict(),
                dec=ae_dec.state_dict(),
                train_codes=train_codes.cpu(),
                test_codes=test_codes.cpu(),
            ),
            cache,
        )

    rows = dict(
        tag=args.tag,
        size=args.size,
        latent=args.latent,
        train=args.train,
        test=args.test,
        ae_epochs=args.ae_epochs,
        decoder_epochs=args.decoder_epochs,
        ae_lr=args.ae_lr,
        decoder_lr=args.decoder_lr,
    )
    rows["ae_recon_iou"], rows["ae_recon_judge"], ae_recon = eval_decoder(
        ae_dec, test_codes, test_y, test_x, judge, args, "ae-mlp"
    )
    g.save_grid(
        os.path.join(args.samples_dir, f"{args.tag}_ae_recon.png"),
        ae_recon[: g.CLASSES * args.samples_per_class],
        g.CLASSES,
        args.samples_per_class,
        args.size,
    )

    # ---- stage 2: decoder on frozen codes --------------------------------
    decoder = g.make_decoder(
        "cnf",
        pixels,
        inputs,
        args.cnf_m,
        args.cnf_k,
        args.hidden,
        args.and_form,
        args.logic,
        args.selection,
        args.forest,
        args.or_form,
    ).to(device)
    print(f"decoder params: {decoder.param_count():,}", flush=True)
    train_decoder(decoder, train_codes, train_y, train_x, args, device)
    cnf_iou, cnf_judge, cnf_recon = eval_decoder(
        decoder, test_codes, test_y, test_x, judge, args, "cnf-frozen", hard=True
    )
    soft_iou, soft_judge, soft_recon = eval_decoder(
        decoder, test_codes, test_y, test_x, judge, args, "cnf-frozen", hard=False
    )
    rows["cnf_recon_iou"] = cnf_iou
    rows["cnf_recon_judge"] = cnf_judge
    rows["cnf_soft_recon_iou"] = soft_iou
    rows["cnf_soft_recon_judge"] = soft_judge
    rows["cnf_params"] = decoder.param_count()
    checkpoint = os.path.join(args.samples_dir, f"{args.tag}_decoder.pt")
    torch.save(
        dict(
            decoder=decoder.state_dict(),
            encoder=enc.state_dict(),
            ae_decoder=ae_dec.state_dict(),
            train_codes=train_codes.cpu(),
            test_codes=test_codes.cpu(),
            train_y=train_y.cpu(),
            test_y=test_y.cpu(),
            args=vars(args),
        ),
        checkpoint,
    )
    rows["checkpoint"] = checkpoint
    print(f"  saved decoder checkpoint to {checkpoint}", flush=True)
    g.save_grid(
        os.path.join(args.samples_dir, f"{args.tag}_cnf_recon.png"),
        cnf_recon[: g.CLASSES * args.samples_per_class],
        g.CLASSES,
        args.samples_per_class,
        args.size,
    )

    # ---- stage 3: sample from simple priors ------------------------------
    rows["priors"] = sample_priors(
        decoder, train_codes, test_codes, test_y, judge, args, device, args.tag, args.samples_dir
    )

    # Control: an MLP decoder on the same frozen codes.
    control = g.SharedMLP(pixels, inputs, args.hidden).to(device)
    train_decoder(control, train_codes, train_y, train_x, args, device)
    mlp_iou, mlp_judge, _ = eval_decoder(
        control, test_codes, test_y, test_x, judge, args, "mlp-frozen"
    )
    rows["control_recon_iou"] = mlp_iou
    rows["control_recon_judge"] = mlp_judge

    with open(args.out, "a") as f:
        f.write(json.dumps(rows) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
