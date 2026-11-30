#!/usr/bin/env python3
"""Train the 28x28 soft-CNF latent GAN used by the web demo.

The recipe is the one that worked at 14x14 in ``GENERATION.md``, scaled up:

    image --encoder--> 32-bit code --latent GAN--> 32-bit code
                                              |
                                      soft-CNF field decoder
                                              |
                                          28x28 image

Stage 1 trains a strong class-conditional MLP autoencoder.  Stage 2 freezes
its encoder and trains a field of one soft CNF per pixel on the frozen binary
codes.  Stage 3 trains a small latent GAN over those codes.  Finally the script
exports only the pieces inference needs -- the latent generator and the CNF
field -- as a float32 ``weights.bin`` plus ``model.json``.

The CNF forward pass here loops over the input dimension rather than building a
``(batch, pixels, clauses, inputs)`` tensor.  It is mathematically identical to
``cnf_generate.SoftCNFField`` but uses enough less memory to fit 28x28 on a T4.

Usage on Colab::

    colab upload -s cnfg experiments/soft_cnf/cnf_gan_demo.py /content/cnf_gan_demo.py
    colab upload -s cnfg experiments/soft_cnf/cnf_generate.py /content/cnf_generate.py
    colab exec -s cnfg -f experiments/soft_cnf/cnf_gan_demo.py \
      --env ARGS='["--size","28","--cnf-m","32","--decoder-epochs","80"]' \
      --timeout 7200

The script writes checkpoints into ``--work-dir`` after every stage, so a
re-run resumes instead of retraining from scratch.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/content"
sys.path.insert(0, _here)

import cnf_generate as g  # noqa: E402

CLASSES = g.CLASSES


# ---------------------------------------------------------------------------
# Memory-efficient CNF field
# ---------------------------------------------------------------------------


class EfficientCNFDecoder(nn.Module):
    """P independent soft CNFs over one shared input, one per output pixel.

    Dense selection, product OR, geomean AND -- the configuration that worked
    in the 14x14 experiment.  The forward loop keeps peak memory at
    ``batch * pixels * clauses`` instead of multiplying that by ``inputs``.
    """

    def __init__(
        self,
        pixels: int,
        inputs: int,
        m: int = 32,
        k: int = 8,
        init_scale: float = 0.5,
        and_form: str = "geomean",
        and_blend: float = 0.5,
    ):
        super().__init__()
        self.P = pixels
        self.n = inputs
        self.m = m
        self.k = k
        self.and_form = and_form
        self.and_blend = and_blend
        self.sel = nn.Parameter(torch.randn(pixels, m, inputs) * init_scale)
        self.sign = nn.Parameter(torch.randn(pixels, m, inputs) * init_scale)

    def forward(self, u: torch.Tensor, tau_sel: float = 0.1, tau_sign: float = 0.3):
        batch = u.shape[0]
        # (P, m, n) gates and literal probabilities.
        gate = torch.sigmoid(self.sel / tau_sel)
        p_soft = torch.sigmoid(self.sign / tau_sign)
        # clause = 1 - prod_i (1 - gate * literal).  Start from the product and
        # fold each input in; no (B, P, m, n) tensor is ever materialised.
        prod = torch.ones(batch, self.P, self.m, device=u.device, dtype=u.dtype)
        for i in range(self.n):
            p_i = p_soft[:, :, i]  # (P, m)
            gate_i = gate[:, :, i]  # (P, m)
            literal = p_i.unsqueeze(0) + (1.0 - 2.0 * p_i).unsqueeze(0) * u[
                :, i
            ].view(batch, 1, 1)
            prod = prod * (1.0 - gate_i.unsqueeze(0) * literal)
        clause = (1.0 - prod).clamp_min(1e-6)
        if self.and_form == "geomean":
            formula = torch.exp(torch.log(clause).mean(dim=2))
        elif self.and_form == "product":
            formula = torch.prod(clause, dim=2)
        elif self.and_form == "product_mean":
            formula = (
                self.and_blend * torch.prod(clause, dim=2)
                + (1.0 - self.and_blend) * clause.mean(dim=2)
            )
        elif self.and_form == "mean":
            formula = clause.mean(dim=2)
        else:
            raise ValueError(f"unknown and_form: {self.and_form}")
        return formula.clamp(0.0, 1.0)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Latent GAN
# ---------------------------------------------------------------------------


class CodeGenerator(nn.Module):
    def __init__(self, latent: int, noise: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise + CLASSES, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, F.one_hot(y, CLASSES).float()], dim=1))


class CodeDiscriminator(nn.Module):
    def __init__(self, latent: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.utils.spectral_norm(nn.Linear(latent + CLASSES, hidden))
        self.fc2 = nn.utils.spectral_norm(nn.Linear(hidden, hidden))
        self.out = nn.Linear(hidden, 1)

    def forward(self, code: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([code, F.one_hot(y, CLASSES).float()], dim=1)
        h = F.leaky_relu(self.fc1(h), 0.2)
        h = F.leaky_relu(self.fc2(h), 0.2)
        return self.out(h)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def geometric(start: float, end: float, t: float) -> float:
    return start * (end / start) ** t


def train_ae(enc, dec, x, y, args, device):
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.ae_lr)
    n = len(x)
    for epoch in range(args.ae_epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, args.ae_batch):
            idx = perm[start : start + args.ae_batch]
            xb, yb = x[idx], y[idx]
            q = torch.sigmoid(enc(xb))
            q_hard = torch.bernoulli(q)
            q = q_hard + q - q.detach()  # straight-through binary code
            u = torch.cat([q, F.one_hot(yb, CLASSES).float()], dim=1)
            p = dec(u)
            loss = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        print(
            f"  ae epoch {epoch + 1:3d}/{args.ae_epochs}: bce "
            f"{total / max(1, n // args.ae_batch):.4f}",
            flush=True,
        )
    return enc, dec


@torch.no_grad()
def encode(enc, x):
    return (torch.sigmoid(enc(x)) > 0.5).float()


def train_decoder(dec, codes, labels, x, args, device):
    opt = torch.optim.Adam(dec.parameters(), lr=args.decoder_lr)
    n = len(x)
    steps_per_epoch = max(1, n // args.decoder_batch)
    total_steps = args.decoder_epochs * steps_per_epoch
    step = 0
    t0 = time.time()
    for epoch in range(args.decoder_epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, args.decoder_batch):
            idx = perm[start : start + args.decoder_batch]
            t = step / max(1, total_steps - 1)
            tau_sel = geometric(1.0, 0.1, t)
            tau_sign = geometric(1.0, 0.3, t)
            u = torch.cat(
                [codes[idx], F.one_hot(labels[idx], CLASSES).float()], dim=1
            )
            p = dec(u, tau_sel=tau_sel, tau_sign=tau_sign)
            loss = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), x[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            step += 1
        print(
            f"  decoder epoch {epoch + 1:3d}/{args.decoder_epochs}: bce "
            f"{total / steps_per_epoch:.4f} tau_sel {tau_sel:.3f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    return dec


@torch.no_grad()
def decode(dec, codes, labels, tau_sel=0.1, tau_sign=0.3):
    u = torch.cat([codes, F.one_hot(labels, CLASSES).float()], dim=1)
    return dec(u, tau_sel=tau_sel, tau_sign=tau_sign)


@torch.no_grad()
def evaluate_decoder(dec, codes, labels, x, judge, name):
    p = decode(dec, codes, labels)
    recon = (p > 0.5).float()
    iou = float(g.iou(recon, x).mean())
    judge_acc = g.judge_accuracy(judge, recon, labels)
    ink = float(recon.mean())
    print(
        f"  {name}: recon IoU {iou:.3f} judge {judge_acc * 100:.2f}% ink {ink:.3f}",
        flush=True,
    )
    return dict(iou=iou, judge=judge_acc, ink=ink)


def class_labels(count: int, per_class: int, device):
    return torch.arange(CLASSES, device=device).repeat_interleave(per_class)[:count]


@torch.no_grad()
def eval_codes(dec, codes, labels, judge, size, tag, samples_dir, per_class=10):
    p = decode(dec, codes, labels)
    samples = (p > 0.5).float()
    judge_acc = g.judge_accuracy(judge, samples, labels)
    ink = float(samples.mean())
    div = float(
        sum(g.pairwise_iou(samples[labels == c]) for c in range(CLASSES))
        / CLASSES
    )
    unique = int(len(torch.unique(codes.round(), dim=0)))
    g.save_grid(
        os.path.join(samples_dir, f"{tag}.png"),
        samples,
        CLASSES,
        per_class,
        size,
    )
    return dict(judge=judge_acc, ink=ink, diversity=div, unique_codes=unique)


def train_gan(gen, disc, codes, labels, dec, judge, args, device, samples_dir):
    latent = codes.shape[1]
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.gan_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.gan_lr, betas=(0.5, 0.999))
    ema = copy.deepcopy(gen).to(device)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()

    n = len(codes)
    steps_per_epoch = max(1, n // args.gan_batch)
    best_score = -1.0
    best_state = None
    for epoch in range(args.gan_epochs):
        perm = torch.randperm(n, device=device)
        d_total = g_total = 0.0
        for start in range(0, n, args.gan_batch):
            idx = perm[start : start + args.gan_batch]
            real = codes[idx]
            y_real = labels[idx]
            b = len(real)

            z = torch.randn(b, args.noise, device=device)
            y_fake = torch.randint(0, CLASSES, (b,), device=device)
            p = torch.sigmoid(gen(z, y_fake))
            fake = torch.bernoulli(p).detach()
            d_real = disc(real, y_real)
            d_fake = disc(fake, y_fake)
            d_loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            for param in disc.parameters():
                param.requires_grad_(False)
            z = torch.randn(b, args.noise, device=device)
            y_fake = torch.randint(0, CLASSES, (b,), device=device)
            p = torch.sigmoid(gen(z, y_fake))
            fake = torch.bernoulli(p)
            fake_ste = fake + p - p.detach()
            g_loss = -disc(fake_ste, y_fake).mean()
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()
            for param in disc.parameters():
                param.requires_grad_(True)

            with torch.no_grad():
                for p_ema, p_now in zip(ema.parameters(), gen.parameters()):
                    p_ema.mul_(0.999).add_(p_now, alpha=0.001)
            d_total += float(d_loss.detach())
            g_total += float(g_loss.detach())

        if (epoch + 1) % args.eval_every == 0 or epoch == args.gan_epochs - 1:
            gen.eval()
            with torch.no_grad():
                labels_eval = class_labels(
                    CLASSES * args.eval_per_class, args.eval_per_class, device
                )
                z = torch.randn(len(labels_eval), args.noise, device=device)
                p = torch.sigmoid(ema(z, labels_eval))
                sample_codes = torch.bernoulli(p)
                metrics = eval_codes(
                    dec,
                    sample_codes,
                    labels_eval,
                    judge,
                    args.size,
                    f"{args.tag}_gan_epoch{epoch + 1:03d}",
                    samples_dir,
                    args.eval_per_class,
                )
            gen.train()
            print(
                f"  gan epoch {epoch + 1:3d}/{args.gan_epochs}: d "
                f"{d_total / steps_per_epoch:.3f} g "
                f"{g_total / steps_per_epoch:.3f} judge "
                f"{metrics['judge'] * 100:5.2f}% ink {metrics['ink']:.3f} "
                f"div {metrics['diversity']:.3f} unique {metrics['unique_codes']}",
                flush=True,
            )
            if metrics["judge"] > best_score:
                best_score = metrics["judge"]
                best_state = copy.deepcopy(ema.state_dict())
    if best_state is not None:
        ema.load_state_dict(best_state)
    print(f"  best GAN judge {best_score * 100:.2f}%", flush=True)
    return ema, best_score


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_web(gen, dec, judge_metrics, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pieces = []
    state = gen.state_dict()
    for name in ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
                 "net.4.weight", "net.4.bias"):
        pieces.append(state[name].detach().cpu().float().numpy())
    pieces.append(dec.sel.detach().cpu().float().numpy())
    pieces.append(dec.sign.detach().cpu().float().numpy())
    flat = np.concatenate([p.reshape(-1) for p in pieces]).astype("<f4")
    flat.tofile(os.path.join(out_dir, "weights.bin"))

    meta = {
        "format": "only-gates-soft-cnf-gan",
        "version": 1,
        "size": args.size,
        "pixels": args.size * args.size,
        "latent": args.latent,
        "classes": CLASSES,
        "generator": {
            "noise": args.noise,
            "hidden": args.gen_hidden,
            "inputs": args.noise + CLASSES,
        },
        "decoder": {
            "m": args.cnf_m,
            "k": args.cnf_k,
            "inputs": args.latent + CLASSES,
            "selection": "dense",
            "andForm": getattr(args, "and_form", "geomean"),
            "andBlend": getattr(args, "and_blend", 0.5),
            "orForm": "product",
            "tauSel": 0.1,
            "tauSign": 0.3,
            "softOutput": True,
        },
        "parameterCount": int(flat.size),
        "weights": "weights.bin",
        "metrics": judge_metrics,
        "training": {
            "train": args.train,
            "aeEpochs": args.ae_epochs,
            "decoderEpochs": args.decoder_epochs,
            "ganEpochs": args.gan_epochs,
            "decoderLr": args.decoder_lr,
            "ganLr": args.gan_lr,
            "cnfM": args.cnf_m,
            "cnfK": args.cnf_k,
            "seed": args.seed,
        },
        "meta": {
            "name": "soft-cnf-gan",
            "source": "MNIST binarised at 0.25, class-conditional 32-bit code.",
            "license": "MNIST-derived weights produced by this repository.",
        },
    }
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"  exported {flat.size:,} float32 weights to {out_dir}", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--noise", type=int, default=32)
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--ae-epochs", type=int, default=25)
    p.add_argument("--ae-batch", type=int, default=256)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--decoder-epochs", type=int, default=80)
    p.add_argument("--decoder-batch", type=int, default=64)
    p.add_argument("--decoder-lr", type=float, default=1e-2)
    p.add_argument("--cnf-m", type=int, default=32)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--gan-epochs", type=int, default=200)
    p.add_argument("--gan-batch", type=int, default=256)
    p.add_argument("--gan-lr", type=float, default=2e-4)
    p.add_argument("--gen-hidden", type=int, default=128)
    p.add_argument("--judge-epochs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="cnfgan28")
    p.add_argument("--work-dir", default="/content/cnf_gan_work")
    p.add_argument("--out-dir", default="/content/cnf_gan_export")
    p.add_argument("--samples-dir", default="/content/cnf_gan_samples")
    p.add_argument("--skip-gan", action="store_true")
    p.add_argument("--export-only", action="store_true")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_gan_demo.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    pixels = args.size * args.size
    inputs = args.latent + CLASSES
    print(
        f"device={device} size={args.size} latent={args.latent} "
        f"pixels={pixels} cnf_m={args.cnf_m}",
        flush=True,
    )
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)

    (train_x, train_y), (test_x, test_y) = g.load_mnist(
        args.size, args.train, args.test
    )
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(
        f"train {tuple(train_x.shape)} test {tuple(test_x.shape)} "
        f"ink {train_x.mean():.3f}",
        flush=True,
    )

    judge_path = os.path.join(args.samples_dir, f"judge_{args.size}_{args.train}_{args.seed}.pt")
    if os.path.exists(judge_path):
        judge = g.Judge(args.size).to(device)
        judge.load_state_dict(torch.load(judge_path, map_location=device))
        judge.eval()
        print(f"loaded judge from {judge_path}", flush=True)
    else:
        judge = g.train_judge(
            train_x, train_y, test_x, test_y, args.size, device, args.judge_epochs
        )
        torch.save(judge.state_dict(), judge_path)

    ae_cache = os.path.join(
        args.work_dir,
        f"ae_{args.size}_{args.latent}_{args.train}_{args.ae_epochs}_{args.ae_lr}.pt",
    )
    enc = g.Encoder(args.size, args.latent).to(device)
    ae_dec = g.SharedMLP(pixels, inputs, args.hidden).to(device)
    if os.path.exists(ae_cache):
        blob = torch.load(ae_cache, map_location=device)
        enc.load_state_dict(blob["enc"])
        ae_dec.load_state_dict(blob["dec"])
        train_codes = blob["train_codes"].to(device)
        test_codes = blob["test_codes"].to(device)
        print(f"loaded cached autoencoder from {ae_cache}", flush=True)
    else:
        train_ae(enc, ae_dec, train_x, train_y, args, device)
        train_codes = encode(enc, train_x)
        test_codes = encode(enc, test_x)
        torch.save(
            dict(
                enc=enc.state_dict(),
                dec=ae_dec.state_dict(),
                train_codes=train_codes.cpu(),
                test_codes=test_codes.cpu(),
            ),
            ae_cache,
        )
    ae_metrics = evaluate_decoder(
        ae_dec, test_codes, test_y, test_x, judge, "ae-mlp"
    )

    dec_cache = os.path.join(
        args.work_dir,
        f"decoder_{args.size}_{args.latent}_{args.cnf_m}_{args.decoder_epochs}.pt",
    )
    dec = EfficientCNFDecoder(pixels, inputs, args.cnf_m, args.cnf_k).to(device)
    print(f"decoder params: {dec.param_count():,}", flush=True)
    if os.path.exists(dec_cache):
        dec.load_state_dict(torch.load(dec_cache, map_location=device))
        print(f"loaded cached decoder from {dec_cache}", flush=True)
    else:
        train_decoder(dec, train_codes, train_y, train_x, args, device)
        torch.save(dec.state_dict(), dec_cache)
    decoder_metrics = evaluate_decoder(
        dec, test_codes, test_y, test_x, judge, "cnf-soft"
    )
    with torch.no_grad():
        order = torch.argsort(test_y)
        recon = (decode(dec, test_codes[order], test_y[order]) > 0.5).float()
        g.save_grid(
            os.path.join(args.samples_dir, f"{args.tag}_recon.png"),
            recon[: CLASSES * 10],
            CLASSES,
            10,
            args.size,
        )

    if args.export_only or args.skip_gan:
        if not args.skip_gan:
            raise SystemExit("--export-only needs --skip-gan to be explicit")
        # Export a deterministic Bernoulli-free fallback is not useful; require
        # a trained generator checkpoint.
        gen_path = os.path.join(args.work_dir, f"gen_{args.tag}.pt")
        if not os.path.exists(gen_path):
            raise SystemExit(f"missing generator checkpoint: {gen_path}")
        gen = CodeGenerator(args.latent, args.noise, args.gen_hidden).to(device)
        blob = torch.load(gen_path, map_location=device)
        gen.load_state_dict(blob["gen"])
        gen.eval()
        metrics = dict(
            ae=ae_metrics,
            decoder=decoder_metrics,
            gan=blob.get("metrics", {}),
        )
        export_web(gen, dec, metrics, args, args.out_dir)
        return

    gen = CodeGenerator(args.latent, args.noise, args.gen_hidden).to(device)
    disc = CodeDiscriminator(args.latent, args.gen_hidden).to(device)
    gen, best = train_gan(
        gen, disc, train_codes, train_y, dec, judge, args, device, args.samples_dir
    )
    gen_path = os.path.join(args.work_dir, f"gen_{args.tag}.pt")
    torch.save(dict(gen=gen.state_dict(), metrics=dict(judge=best)), gen_path)

    with torch.no_grad():
        labels_eval = class_labels(CLASSES * args.eval_per_class, args.eval_per_class, device)
        z = torch.randn(len(labels_eval), args.noise, device=device)
        codes = torch.bernoulli(torch.sigmoid(gen(z, labels_eval)))
        gan_metrics = eval_codes(
            dec,
            codes,
            labels_eval,
            judge,
            args.size,
            f"{args.tag}_gan_final",
            args.samples_dir,
            args.eval_per_class,
        )
    print(f"  final GAN samples: {gan_metrics}", flush=True)
    metrics = dict(ae=ae_metrics, decoder=decoder_metrics, gan=gan_metrics)
    meta = export_web(gen, dec, metrics, args, args.out_dir)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
