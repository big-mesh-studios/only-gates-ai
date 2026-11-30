#!/usr/bin/env python3
"""Train a prior over the 32-bit latent codes of a soft-CNF decoder.

This is the stable-diffusion split in miniature:

    image --encoder--> 32-bit code --prior--> 32-bit code --soft CNF--> image

The CNF field is the decoder; the prior is either a latent GAN or a latent
DDPM.  Both are small MLPs because the code is only 32 bits.  The script loads
the decoder checkpoint produced by ``cnf_latent.py`` and measures whether a
learned prior produces codes that decode to recognisable, diverse digits.

Usage::

    python cnf_prior.py --checkpoint samples/t4_latent_l32_bin_soft_decoder.pt \
        --prior gan --epochs 200
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")

import cnf_generate as g


# ---------------------------------------------------------------------------
# Code-space models
# ---------------------------------------------------------------------------


class CodeGenerator(nn.Module):
    def __init__(self, latent: int, noise: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise + g.CLASSES, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, z, y):
        return self.net(torch.cat([z, F.one_hot(y, g.CLASSES).float()], dim=1))


class CodeDiscriminator(nn.Module):
    def __init__(self, latent: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.utils.spectral_norm(nn.Linear(latent + g.CLASSES, hidden))
        self.fc2 = nn.utils.spectral_norm(nn.Linear(hidden, hidden))
        self.out = nn.Linear(hidden, 1)

    def forward(self, code, y):
        h = torch.cat([code, F.one_hot(y, g.CLASSES).float()], dim=1)
        h = F.leaky_relu(self.fc1(h), 0.2)
        h = F.leaky_relu(self.fc2(h), 0.2)
        return self.out(h)


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class CodeDenoiser(nn.Module):
    def __init__(self, latent: int, hidden: int = 256, time_dim: int = 32):
        super().__init__()
        self.time_dim = time_dim
        self.time = nn.Sequential(
            nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.net = nn.Sequential(
            nn.Linear(latent + g.CLASSES + hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, x, t, y):
        temb = self.time(sinusoidal(t, self.time_dim))
        h = torch.cat([x, F.one_hot(y, g.CLASSES).float(), temb], dim=1)
        return self.net(h)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_codes(decoder, codes, labels, judge, size, tag, kind, samples_dir, per_class=10):
    decoder.eval()
    u = torch.cat([codes, F.one_hot(labels, g.CLASSES).float()], dim=1)
    p = decoder(u, tau_sel=0.1, tau_sign=0.3, hard=False)
    samples = (p > 0.5).float()
    judge_acc = g.judge_accuracy(judge, samples, labels)
    ink = float(samples.mean())
    div = float(
        sum(g.pairwise_iou(samples[labels == c]) for c in range(g.CLASSES)) / g.CLASSES
    )
    unique = len(torch.unique(codes.round(), dim=0))
    g.save_grid(
        os.path.join(samples_dir, f"{tag}_{kind}.png"),
        samples,
        g.CLASSES,
        per_class,
        size,
    )
    return dict(judge=judge_acc, ink=ink, diversity=div, unique_codes=unique)


def class_labels(n: int, per_class: int, device):
    return torch.arange(g.CLASSES, device=device).repeat_interleave(per_class)[:n]


# ---------------------------------------------------------------------------
# Prior: latent GAN
# ---------------------------------------------------------------------------


def train_gan(codes, labels, decoder, judge, args, device):
    latent = codes.shape[1]
    gen = CodeGenerator(latent, args.noise, args.hidden).to(device)
    disc = CodeDiscriminator(latent, args.hidden).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    ema = type(gen)(latent, args.noise, args.hidden).to(device)
    ema.load_state_dict(gen.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()

    n = len(codes)
    steps_per_epoch = max(1, n // args.batch)
    best_score = -1.0
    best_state = None
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        d_total = g_total = 0.0
        for start in range(0, n, args.batch):
            idx = perm[start : start + args.batch]
            real = codes[idx]
            y_real = labels[idx]
            b = len(real)

            z = torch.randn(b, args.noise, device=device)
            y_fake = torch.randint(0, g.CLASSES, (b,), device=device)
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
            y_fake = torch.randint(0, g.CLASSES, (b,), device=device)
            p = torch.sigmoid(gen(z, y_fake))
            fake = torch.bernoulli(p)
            fake_ste = fake + p - p.detach()
            d_fake = disc(fake_ste, y_fake)
            g_loss = -d_fake.mean()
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

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            gen.eval()
            with torch.no_grad():
                labels_eval = class_labels(g.CLASSES * args.eval_per_class, args.eval_per_class, device)
                z = torch.randn(len(labels_eval), args.noise, device=device)
                p = torch.sigmoid(ema(z, labels_eval))
                sample_codes = torch.bernoulli(p)
                metrics = eval_codes(
                    decoder,
                    sample_codes,
                    labels_eval,
                    judge,
                    args.size,
                    args.tag,
                    f"gan_epoch{epoch + 1:03d}",
                    args.samples_dir,
                    args.eval_per_class,
                )
            print(
                f"  gan epoch {epoch + 1:3d}/{args.epochs}: d {d_total / steps_per_epoch:.3f} "
                f"g {g_total / steps_per_epoch:.3f} judge {metrics['judge'] * 100:5.2f}% "
                f"ink {metrics['ink']:.3f} div {metrics['diversity']:.3f} "
                f"unique {metrics['unique_codes']}",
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
# Prior: latent DDPM
# ---------------------------------------------------------------------------


def make_schedule(steps: int, device):
    # Cosine schedule (Nichol & Dhariwal).
    s = 0.008
    x = torch.linspace(0, steps, steps + 1, device=device)
    ac = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(1e-5, 0.999)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar


def train_ddpm(codes, labels, decoder, judge, args, device):
    latent = codes.shape[1]
    model = CodeDenoiser(latent, args.hidden, args.time_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    betas, alphas, alpha_bar = make_schedule(args.diffusion_steps, device)
    n = len(codes)
    best_score = -1.0
    best_state = None
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        steps = 0
        for start in range(0, n, args.batch):
            idx = perm[start : start + args.batch]
            x0 = codes[idx]
            y = labels[idx]
            t = torch.randint(0, args.diffusion_steps, (len(x0),), device=device)
            eps = torch.randn_like(x0)
            ab = alpha_bar[t][:, None]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            pred = model(xt, t, y)
            loss = F.mse_loss(pred, eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            sample_codes = sample_ddpm(
                model, betas, alphas, alpha_bar, args, device, args.eval_per_class
            )
            labels_eval = class_labels(g.CLASSES * args.eval_per_class, args.eval_per_class, device)
            metrics = eval_codes(
                decoder,
                sample_codes,
                labels_eval,
                judge,
                args.size,
                args.tag,
                f"ddpm_epoch{epoch + 1:03d}",
                args.samples_dir,
                args.eval_per_class,
            )
            print(
                f"  ddpm epoch {epoch + 1:3d}/{args.epochs}: mse {total / steps:.4f} "
                f"judge {metrics['judge'] * 100:5.2f}% ink {metrics['ink']:.3f} "
                f"div {metrics['diversity']:.3f} unique {metrics['unique_codes']}",
                flush=True,
            )
            if metrics["judge"] > best_score:
                best_score = metrics["judge"]
                best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best DDPM judge {best_score * 100:.2f}%", flush=True)
    return model, best_score


@torch.no_grad()
def sample_ddpm(model, betas, alphas, alpha_bar, args, device, per_class):
    model.eval()
    labels = class_labels(g.CLASSES * per_class, per_class, device)
    x = torch.randn(len(labels), args.latent, device=device)
    steps = args.diffusion_steps
    for t in reversed(range(steps)):
        tt = torch.full((len(x),), t, device=device, dtype=torch.long)
        eps = model(x, tt, labels)
        ab = alpha_bar[t]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(0.0, 1.0)
        if t > 0:
            ab_prev = alpha_bar[t - 1]
            alpha_t = alphas[t]
            beta_t = betas[t]
            mean = (
                ab_prev.sqrt() * beta_t / (1 - ab) * x0
                + alpha_t.sqrt() * (1 - ab_prev) / (1 - ab) * x
            )
            var = beta_t * (1 - ab_prev) / (1 - ab)
            x = mean + var.sqrt() * torch.randn_like(x)
        else:
            x = x0
    return (x > 0.5).float()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prior", choices=["gan", "ddpm"], default="gan")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--noise", type=int, default=32)
    p.add_argument("--time-dim", type=int, default=32)
    p.add_argument("--diffusion-steps", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-per-class", type=int, default=10)
    p.add_argument("--control", action="store_true", help="also decode the same codes with the MLP control")
    p.add_argument("--samples-per-class", type=int, default=10)
    p.add_argument("--tag", default="prior")
    p.add_argument("--out", default="experiments/soft_cnf/prior_results.jsonl")
    p.add_argument("--samples-dir", default="experiments/soft_cnf/samples")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_prior.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device)
    ca = ckpt["args"]
    args.latent = ca["latent"]
    args.size = ca["size"]
    pixels = args.size * args.size
    inputs = args.latent + g.CLASSES
    decoder = g.make_decoder(
        "cnf",
        pixels,
        inputs,
        ca["cnf_m"],
        ca["cnf_k"],
        ca["hidden"],
        ca["and_form"],
        ca["logic"],
        ca["selection"],
        ca["forest"],
        ca["or_form"],
    ).to(device)
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()

    train_codes = ckpt["train_codes"].to(device)
    train_y = ckpt["train_y"].to(device)
    test_codes = ckpt["test_codes"].to(device)
    test_y = ckpt["test_y"].to(device)
    print(
        f"loaded decoder: latent={args.latent} size={args.size} params={decoder.param_count():,} "
        f"train={len(train_codes)}",
        flush=True,
    )

    judge_path = os.path.join(args.samples_dir, f"judge_{args.size}_10000_0.pt")
    if os.path.exists(judge_path):
        judge = g.Judge(args.size).to(device)
        judge.load_state_dict(torch.load(judge_path, map_location=device))
        judge.eval()
    else:
        raise SystemExit(f"missing judge checkpoint: {judge_path}")

    rows = dict(
        tag=args.tag,
        prior=args.prior,
        epochs=args.epochs,
        latent=args.latent,
        checkpoint=args.checkpoint,
    )

    # Baselines: the true aggregate codes, and independent marginals.
    labels_eval = class_labels(g.CLASSES * args.eval_per_class, args.eval_per_class, device)
    idx = torch.randint(0, len(test_codes), (len(labels_eval),), device=device)
    aggregate_codes = test_codes[idx]
    aggregate_labels = test_y[idx]
    rows["aggregate"] = eval_codes(
        decoder,
        aggregate_codes,
        aggregate_labels,
        judge,
        args.size,
        args.tag,
        "aggregate",
        args.samples_dir,
        args.eval_per_class,
    )
    control = None
    if args.control:
        control = g.SharedMLP(pixels, inputs, ca["hidden"]).to(device)
        control.load_state_dict(ckpt["ae_decoder"])
        control.eval()
        rows["aggregate_control"] = eval_codes(
            control,
            aggregate_codes,
            aggregate_labels,
            judge,
            args.size,
            args.tag,
            "aggregate_control",
            args.samples_dir,
            args.eval_per_class,
        )
    mean = train_codes.mean(0)
    std = train_codes.std(0).clamp_min(1e-3)
    gauss = (mean + std * torch.randn(len(labels_eval), args.latent, device=device)).clamp(0, 1)
    rows["gaussian"] = eval_codes(
        decoder, gauss, labels_eval, judge, args.size, args.tag, "gaussian", args.samples_dir, args.eval_per_class
    )
    bern = torch.bernoulli(mean.expand(len(labels_eval), -1))
    rows["bernoulli"] = eval_codes(
        decoder, bern, labels_eval, judge, args.size, args.tag, "bernoulli", args.samples_dir, args.eval_per_class
    )
    print(f"  aggregate {rows['aggregate']}", flush=True)
    print(f"  gaussian  {rows['gaussian']}", flush=True)
    print(f"  bernoulli {rows['bernoulli']}", flush=True)

    if args.prior == "gan":
        gen, best = train_gan(train_codes, train_y, decoder, judge, args, device)
        gen.eval()
        with torch.no_grad():
            z = torch.randn(len(labels_eval), args.noise, device=device)
            codes = torch.bernoulli(torch.sigmoid(gen(z, labels_eval)))
        rows["best_epoch_judge"] = best
        rows["learned"] = eval_codes(
            decoder, codes, labels_eval, judge, args.size, args.tag, "gan_final", args.samples_dir, args.eval_per_class
        )
        if control is not None:
            rows["learned_control"] = eval_codes(
                control, codes, labels_eval, judge, args.size, args.tag, "gan_control", args.samples_dir, args.eval_per_class
            )
        torch.save(dict(gen=gen.state_dict(), args=vars(args)), os.path.join(args.samples_dir, f"{args.tag}_gan.pt"))
    else:
        model, best = train_ddpm(train_codes, train_y, decoder, judge, args, device)
        betas, alphas, alpha_bar = make_schedule(args.diffusion_steps, device)
        codes = sample_ddpm(
            model, betas, alphas, alpha_bar, args, device, args.eval_per_class
        )
        rows["best_epoch_judge"] = best
        rows["learned"] = eval_codes(
            decoder, codes, labels_eval, judge, args.size, args.tag, "ddpm_final", args.samples_dir, args.eval_per_class
        )
        if control is not None:
            rows["learned_control"] = eval_codes(
                control, codes, labels_eval, judge, args.size, args.tag, "ddpm_control", args.samples_dir, args.eval_per_class
            )
        torch.save(dict(model=model.state_dict(), args=vars(args)), os.path.join(args.samples_dir, f"{args.tag}_ddpm.pt"))

    print(json.dumps(rows, indent=2), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
