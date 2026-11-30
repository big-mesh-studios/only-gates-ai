#!/usr/bin/env python3
"""Can a field of soft-CNF units generate MNIST digits?

The soft-CNF layer in ``soft_cnf.py`` has one scalar output (the formula
value).  To produce an image we therefore instantiate one independent CNF
unit per output pixel:

    pixel p = CNF_p(z, class_one_hot)      p = 0 .. P-1

Each unit has its own selection and sign logits, so it is the "multiply the
number of models by the number of outputs" construction.  The shared input is
a small stochastic latent code ``z`` plus the class one-hot.  Diversity in the
generated image comes from ``z``; this is the stochastic-latent decoder that
the earlier per-pixel-readout experiments identified as the missing piece.

Two training modes:

* ``vae`` -- a small conv encoder maps a digit to a d-bit Bernoulli code and
  the CNF field decodes it.  This is the capacity / reconstruction check.
* ``gan`` -- the CNF field is the generator, conditioned on z and a class, and
  a small CNN discriminator (with an auxiliary class head) supplies the loss.
  This is the actual generation test.

A per-pixel MLP and a shared MLP with matched parameter counts are the
controls, so a positive result is attributable to the CNF field rather than to
"a latent plus a decoder" in general.

Needs PyTorch and torchvision only.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

CLASSES = 10


# ---------------------------------------------------------------------------
# Data and small utilities
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mnist(size: int, train_limit: int, test_limit: int, root: str = "/tmp/mnist"):
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(root, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root, train=False, download=True, transform=transform)

    def pack(dataset, limit):
        total = len(dataset) if limit <= 0 else min(limit, len(dataset))
        images = torch.stack([dataset[i][0] for i in range(total)])
        labels = torch.tensor([dataset[i][1] for i in range(total)])
        if size != 28:
            images = F.avg_pool2d(images, 28 // size)
        bits = (images >= 0.25).float().flatten(1)
        return bits, labels

    return pack(train_set, train_limit), pack(test_set, test_limit)


def load_split(size: int, train_limit: int, test_limit: int, root: str = "/tmp/mnist"):
    return load_mnist(size, train_limit, test_limit, root=root)


def geometric(start: float, end: float, t: float) -> float:
    return start * (end / start) ** t


def iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row IoU of two binary matrices, returned as a vector."""
    inter = (a * b).sum(dim=1)
    union = ((a + b) > 0).sum(dim=1).clamp_min(1)
    return inter / union


def pairwise_iou(bits: torch.Tensor) -> float:
    """Mean off-diagonal IoU inside one set of samples."""
    n = bits.shape[0]
    if n < 2:
        return 0.0
    inter = bits @ bits.t()
    union = bits.sum(dim=1)[:, None] + bits.sum(dim=1)[None, :] - inter
    values = inter / union.clamp_min(1)
    return float((values.sum() - values.diag().sum()) / (n * (n - 1)))


def save_grid(path: str, bits: torch.Tensor, rows: int, cols: int, size: int, upscale: int = 10):
    """Save a rows x cols grid of binary images (row-major) as a PNG."""
    bits = bits.detach().cpu().reshape(rows, cols, size, size)
    gap = 2
    canvas = torch.zeros(rows * (size + gap) + gap, cols * (size + gap) + gap)
    for r in range(rows):
        for c in range(cols):
            y = gap + r * (size + gap)
            x = gap + c * (size + gap)
            canvas[y : y + size, x : x + size] = bits[r, c]
    image = (canvas.numpy() * 255).astype("uint8")
    Image.fromarray(image, mode="L").resize(
        (canvas.shape[1] * upscale, canvas.shape[0] * upscale), Image.NEAREST
    ).save(path)


# ---------------------------------------------------------------------------
# Soft-CNF field: one single-output CNF per pixel
# ---------------------------------------------------------------------------


class SoftCNFField(nn.Module):
    """P independent soft k-CNF formulas sharing one input code.

    Parameters are ``sel`` and ``sign`` of shape (P, m, n_in).  The forward
    pass is the exact soft-CNF layer from ``soft_cnf.py`` applied per pixel.
    """

    def __init__(
        self,
        outputs: int,
        inputs: int,
        m: int = 8,
        k: int = 4,
        init_scale: float = 0.5,
        logic: str = "cnf",
        selection: str = "topk",
        or_form: str = "product",
        or_blend: float = 0.5,
    ):
        super().__init__()
        self.P = outputs
        self.n = inputs
        self.m = m
        self.k = k
        self.logic = logic
        self.selection = selection
        self.or_form = or_form
        self.or_blend = or_blend
        self.sel = nn.Parameter(torch.randn(outputs, m, inputs) * init_scale)
        self.sign = nn.Parameter(torch.randn(outputs, m, inputs) * init_scale)

    def forward(
        self,
        u: torch.Tensor,
        tau_sel: float = 1.0,
        tau_sign: float = 1.0,
        hard: bool = False,
        and_form: str = "geomean",
        and_blend: float = 0.5,
    ) -> torch.Tensor:
        batch = u.shape[0]
        n = self.n

        p_soft = torch.sigmoid(self.sign / tau_sign)  # (P, m, n)
        if hard:
            p = (p_soft > 0.5).float()
        else:
            p = p_soft
        literal = p.unsqueeze(0) + (1.0 - 2.0 * p).unsqueeze(0) * u.unsqueeze(1).unsqueeze(1)

        if hard or self.selection == "dense":
            if hard:
                idx = self.sel.topk(self.k, dim=2).indices
                gate = torch.zeros_like(self.sel).scatter_(2, idx, 1.0)
            else:
                gate = torch.sigmoid(self.sel / tau_sel)
            effective = gate.unsqueeze(0) * literal
        else:
            # Straight-through top-k: hard selection forward, soft gate backward,
            # exactly the ``selection="topk"`` mode of soft_cnf.py.
            idx = self.sel.topk(self.k, dim=2).indices
            mask = torch.zeros_like(self.sel).scatter_(2, idx, 1.0)
            soft = torch.sigmoid(self.sel / tau_sel)
            gate = mask + soft - soft.detach()
            effective = gate.unsqueeze(0) * literal

        if self.logic == "cnf":
            # clause = OR of literals; formula = AND of clauses.
            if hard or self.or_form == "product":
                clause = 1.0 - torch.prod(1.0 - effective, dim=3)  # (B, P, m)
            elif self.or_form == "sum":
                # Exact OR on binary literals, but the gradient is 1 per
                # selected literal instead of prod(1 - other literals).
                clause = effective.sum(dim=3).clamp(0.0, 1.0)
            elif self.or_form == "max":
                clause = effective.max(dim=3).values
            elif self.or_form == "product_mean":
                product_or = 1.0 - torch.prod(1.0 - effective, dim=3)
                mean_literal = effective.sum(dim=3) / max(1, self.k)
                clause = (self.or_blend * product_or + (1.0 - self.or_blend) * mean_literal).clamp(0.0, 1.0)
            else:
                raise ValueError(f"unknown or_form: {self.or_form}")
            if hard or and_form == "product":
                formula = torch.prod(clause, dim=2)
            elif and_form == "geomean":
                formula = torch.exp(torch.log(clause.clamp_min(1e-6)).mean(dim=2))
            elif and_form == "product_mean":
                formula = and_blend * torch.prod(clause, dim=2) + (1.0 - and_blend) * clause.mean(dim=2)
            elif and_form == "mean":
                formula = clause.mean(dim=2)
            else:
                raise ValueError(f"unknown and_form: {and_form}")
        elif self.logic == "dnf":
            # term = AND of literals; formula = OR of terms (the De Morgan dual).
            # For an AND, an unselected literal is the identity 1, not 0.
            and_literal = 1.0 - gate.unsqueeze(0) * (1.0 - literal)
            if hard or self.or_form == "product":
                term = torch.prod(and_literal, dim=3)  # (B, P, m)
            elif self.or_form in ("min", "sum"):
                # Exact AND on binary literals, gradient to the minimum literal.
                term = and_literal.min(dim=3).values
            elif self.or_form == "product_mean":
                term = (
                    self.or_blend * torch.prod(and_literal, dim=3)
                    + (1.0 - self.or_blend) * and_literal.mean(dim=3)
                )
            else:
                raise ValueError(f"unknown inner form for dnf: {self.or_form}")
            if hard or and_form == "product":
                formula = 1.0 - torch.prod(1.0 - term, dim=2)
            elif and_form == "geomean":
                formula = 1.0 - torch.exp(torch.log((1.0 - term).clamp_min(1e-6)).mean(dim=2))
            elif and_form == "product_mean":
                formula = and_blend * (1.0 - torch.prod(1.0 - term, dim=2)) + (1.0 - and_blend) * term.mean(dim=2)
            elif and_form == "mean":
                formula = term.mean(dim=2)
            else:
                raise ValueError(f"unknown and_form: {and_form}")
        else:
            raise ValueError(f"unknown logic: {self.logic}")
        return formula.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Decoders: CNF field, per-pixel MLP, shared MLP
# ---------------------------------------------------------------------------


class CNFDecoder(nn.Module):
    def __init__(
        self,
        pixels: int,
        inputs: int,
        m: int,
        k: int,
        and_form: str = "geomean",
        logic: str = "cnf",
        selection: str = "topk",
        or_form: str = "product",
    ):
        super().__init__()
        self.field = SoftCNFField(
            pixels,
            inputs,
            m=m,
            k=k,
            logic=logic,
            selection=selection,
            or_form=or_form,
        )
        self.and_form = and_form
        self.args = dict(
            m=m, k=k, inputs=inputs, logic=logic, selection=selection, or_form=or_form
        )

    def forward(self, u, tau_sel=1.0, tau_sign=1.0, hard=False):
        return self.field(
            u, tau_sel=tau_sel, tau_sign=tau_sign, hard=hard, and_form=self.and_form
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PerPixelMLP(nn.Module):
    """P independent one-hidden-layer MLPs, one per output pixel."""

    def __init__(self, pixels: int, inputs: int, hidden: int):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(pixels, inputs, hidden) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(pixels, hidden))
        self.W2 = nn.Parameter(torch.randn(pixels, hidden) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(pixels))
        self.args = dict(hidden=hidden, inputs=inputs)

    def forward(self, u, tau_sel=1.0, tau_sign=1.0, hard=False):
        h = torch.einsum("bn,pnh->bph", u, self.W1) + self.b1
        h = F.relu(h)
        out = torch.einsum("bph,ph->bp", h, self.W2) + self.b2
        return torch.sigmoid(out)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SharedMLP(nn.Module):
    def __init__(self, pixels: int, inputs: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, pixels),
            nn.Sigmoid(),
        )
        self.args = dict(hidden=hidden, inputs=inputs)

    def forward(self, u, tau_sel=1.0, tau_sign=1.0, hard=False):
        return self.net(u)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ForestDecoder(nn.Module):
    """K independent copies of a decoder, averaged at the output.

    This is the forest/vote readout from the classifier experiments applied to
    generation: the members disagree, and the mean is a smoother estimate of
    the pixel probability than any single member.  At hard evaluation the mean
    of the members' 0/1 formulas is a vote fraction.
    """

    def __init__(self, factory, members: int):
        super().__init__()
        self.members = nn.ModuleList([factory() for _ in range(members)])
        self.members_count = members

    def forward(self, u, tau_sel=1.0, tau_sign=1.0, hard=False):
        values = torch.stack(
            [m(u, tau_sel=tau_sel, tau_sign=tau_sign, hard=hard) for m in self.members],
            dim=0,
        )
        return values.mean(dim=0)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def make_decoder(
    kind: str,
    pixels: int,
    inputs: int,
    m: int,
    k: int,
    hidden: int,
    and_form: str = "geomean",
    logic: str = "cnf",
    selection: str = "topk",
    forest: int = 1,
    or_form: str = "product",
):
    if kind == "cnf":
        factory = lambda: CNFDecoder(
            pixels,
            inputs,
            m,
            k,
            and_form=and_form,
            logic=logic,
            selection=selection,
            or_form=or_form,
        )
    elif kind == "mlp":
        factory = lambda: PerPixelMLP(pixels, inputs, hidden)
    elif kind == "shared":
        factory = lambda: SharedMLP(pixels, inputs, hidden)
    else:
        raise ValueError(f"unknown decoder: {kind}")
    if forest > 1:
        return ForestDecoder(factory, forest)
    return factory()


# ---------------------------------------------------------------------------
# Encoder (VAE mode)
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    def __init__(self, size: int, latent: int):
        super().__init__()
        self.size = size
        self.conv1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.fc = nn.Linear(64 * 4 * 4, 128)
        self.out = nn.Linear(128, latent)

    def forward(self, x):
        h = x.reshape(-1, 1, self.size, self.size)
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))
        h = F.adaptive_avg_pool2d(h, (4, 4)).flatten(1)
        h = F.relu(self.fc(h))
        return self.out(h)


# ---------------------------------------------------------------------------
# Judge: an independent float CNN, only used for evaluation
# ---------------------------------------------------------------------------


class Judge(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 4 * 4, CLASSES)

    def forward(self, x):
        h = x.reshape(-1, 1, self.size, self.size)
        h = F.max_pool2d(F.relu(self.conv1(h)), 2)
        h = F.max_pool2d(F.relu(self.conv2(h)), 2)
        h = F.adaptive_avg_pool2d(h, (4, 4)).flatten(1)
        return self.fc(h)


def train_judge(train_x, train_y, test_x, test_y, size, device, epochs=3):
    judge = Judge(size).to(device)
    opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
    batch = 256
    for epoch in range(epochs):
        judge.train()
        perm = torch.randperm(len(train_x), device=device)
        correct = 0
        for start in range(0, len(train_x), batch):
            idx = perm[start : start + batch]
            logits = judge(train_x[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += (logits.argmax(1) == train_y[idx]).sum().item()
        judge.eval()
        with torch.no_grad():
            right = 0
            for start in range(0, len(test_x), 512):
                logits = judge(test_x[start : start + 512])
                right += (logits.argmax(1) == test_y[start : start + 512]).sum().item()
        print(
            f"  judge epoch {epoch + 1}/{epochs}: train {correct / len(train_x) * 100:.2f}% "
            f"test {right / len(test_x) * 100:.2f}%",
            flush=True,
        )
    judge.eval()
    return judge


@torch.no_grad()
def judge_accuracy(judge, bits, labels) -> float:
    if len(bits) == 0:
        return 0.0
    return float((judge(bits).argmax(1) == labels).float().mean())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(decoder, test_x, test_y, judge, args, device, encoder=None):
    pixels = args.pixels
    latent = args.latent
    rows, cols = CLASSES, args.samples_per_class

    # Reconstruction through the learned encoder, if there is one.
    recon = None
    if encoder is not None:
        q = torch.sigmoid(encoder(test_x))
        z = (q > 0.5).float()
        u = torch.cat([z, F.one_hot(test_y, CLASSES).float()], dim=1)
        p = decoder(u, tau_sel=0.1, tau_sign=0.3, hard=True)
        recon = (p > 0.5).float()
        recon_iou = float(iou(recon, test_x).mean())
        recon_judge = judge_accuracy(judge, recon, test_y)
    else:
        recon_iou = float("nan")
        recon_judge = float("nan")

    # Prior samples: one latent per sample, class labels in a grid.
    labels = torch.arange(CLASSES, device=device).repeat_interleave(cols)
    z = torch.bernoulli(torch.full((len(labels), latent), 0.5, device=device))
    u = torch.cat([z, F.one_hot(labels, CLASSES).float()], dim=1)
    p = decoder(u, tau_sel=0.1, tau_sign=0.3, hard=True)
    samples = (p > 0.5).float()

    # A second set from Bernoulli(p), to show the difference between the
    # deterministic circuit output and a stochastic draw from it.
    draws = torch.bernoulli(p)

    sample_judge = judge_accuracy(judge, samples, labels)
    draw_judge = judge_accuracy(judge, draws, labels)

    # Ink statistics and diversity.
    ink = float(samples.mean())
    real_ink = float(test_x.mean())
    blank = float((samples.sum(1) < 5).float().mean())

    div = []
    real_div = []
    for c in range(CLASSES):
        mask = labels == c
        div.append(pairwise_iou(samples[mask]))
        real_mask = test_y == c
        real_div.append(pairwise_iou(test_x[real_mask][:cols]))
    sample_diversity = float(sum(div) / len(div))
    real_diversity = float(sum(real_div) / len(real_div))

    # Distance to the class prototype: high IoU means "class mean blob".
    prototypes = torch.stack(
        [test_x[test_y == c].mean(0) for c in range(CLASSES)]
    )
    prototypes = (prototypes > 0.25).float()
    proto_iou = float(iou(samples, prototypes[labels]).mean())

    return dict(
        recon_iou=recon_iou,
        recon_judge=recon_judge,
        sample_judge=sample_judge,
        draw_judge=draw_judge,
        sample_ink=ink,
        real_ink=real_ink,
        blank_rate=blank,
        sample_diversity=sample_diversity,
        real_diversity=real_diversity,
        prototype_iou=proto_iou,
    ), samples, recon


# ---------------------------------------------------------------------------
# VAE mode
# ---------------------------------------------------------------------------


def train_vae(decoder, encoder, train_x, train_y, test_x, test_y, judge, args, device):
    pixels = args.pixels
    latent = args.latent
    opt = torch.optim.Adam(
        list(decoder.parameters()) + list(encoder.parameters()), lr=args.lr
    )
    batch = args.batch
    steps = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        t = epoch / max(1, args.epochs - 1)
        tau_sel = geometric(args.tau_sel_start, args.tau_sel_end, t)
        tau_sign = geometric(args.tau_sign_start, args.tau_sign_end, t)
        decoder.train()
        encoder.train()
        perm = torch.randperm(len(train_x), device=device)
        total_rec = total_kl = 0.0
        for start in range(0, len(train_x), batch):
            idx = perm[start : start + batch]
            x = train_x[idx]
            y = train_y[idx]
            logits = encoder(x)
            q = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
            z_hard = torch.bernoulli(q)
            z = z_hard + q - q.detach()  # straight-through binary code
            u = torch.cat([z, F.one_hot(y, CLASSES).float()], dim=1)
            p = decoder(u, tau_sel=tau_sel, tau_sign=tau_sign, hard=False)
            rec = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), x, reduction="none").sum(1).mean()
            kl = (q * torch.log(2 * q) + (1 - q) * torch.log(2 * (1 - q))).sum(1).mean()
            loss = rec + args.beta * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(decoder.parameters()) + list(encoder.parameters()), 5.0
            )
            opt.step()
            total_rec += float(rec.detach())
            total_kl += float(kl.detach())
            steps += 1
        print(
            f"  epoch {epoch + 1:3d}/{args.epochs}: rec {total_rec / max(1, len(train_x) // batch):.3f} "
            f"kl {total_kl / max(1, len(train_x) // batch):.3f} "
            f"tau_sel {tau_sel:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    return steps


# ---------------------------------------------------------------------------
# GAN mode
# ---------------------------------------------------------------------------


class Discriminator(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size
        self.conv1 = nn.utils.spectral_norm(nn.Conv2d(1, 32, 3, stride=2, padding=1))
        self.conv2 = nn.utils.spectral_norm(nn.Conv2d(32, 64, 3, stride=2, padding=1))
        self.fc = nn.utils.spectral_norm(nn.Linear(64 * 4 * 4, 128))
        self.adv = nn.Linear(128, 1)
        self.aux = nn.Linear(128, CLASSES)

    def forward(self, x):
        h = x.reshape(-1, 1, self.size, self.size)
        h = F.leaky_relu(self.conv1(h), 0.2)
        h = F.leaky_relu(self.conv2(h), 0.2)
        h = F.adaptive_avg_pool2d(h, (4, 4)).flatten(1)
        h = F.leaky_relu(self.fc(h), 0.2)
        return self.adv(h), self.aux(h)


def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def train_gan(decoder, train_x, train_y, test_x, test_y, judge, args, device):
    latent = args.latent
    disc = Discriminator(args.size).to(device)
    opt_g = torch.optim.Adam(decoder.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    ema = copy.deepcopy(decoder).to(device)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()

    batch = args.batch
    steps = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        t = epoch / max(1, args.epochs - 1)
        tau_sel = geometric(args.tau_sel_start, args.tau_sel_end, t)
        tau_sign = geometric(args.tau_sign_start, args.tau_sign_end, t)
        decoder.train()
        disc.train()
        perm = torch.randperm(len(train_x), device=device)
        d_total = g_total = 0.0
        for start in range(0, len(train_x), batch):
            idx = perm[start : start + batch]
            real = train_x[idx]
            y_real = train_y[idx]
            n = len(real)

            # --- discriminator step -------------------------------------
            z = torch.rand(n, latent, device=device)
            y_fake = torch.randint(0, CLASSES, (n,), device=device)
            u = torch.cat([z, F.one_hot(y_fake, CLASSES).float()], dim=1)
            p = decoder(u, tau_sel=tau_sel, tau_sign=tau_sign, hard=False)
            fake = torch.bernoulli(p).detach()

            d_real, aux_real = disc(real)
            d_fake, aux_fake = disc(fake)
            if args.gan_loss == "hinge":
                adv = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
            else:
                adv = F.binary_cross_entropy_with_logits(
                    d_real, torch.ones_like(d_real)
                ) + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
            aux = F.cross_entropy(aux_real, y_real) + F.cross_entropy(aux_fake, y_fake)
            d_loss = adv + args.aux_weight * aux
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # --- generator step -----------------------------------------
            for param in disc.parameters():
                param.requires_grad_(False)
            z = torch.rand(n, latent, device=device)
            y_fake = torch.randint(0, CLASSES, (n,), device=device)
            u = torch.cat([z, F.one_hot(y_fake, CLASSES).float()], dim=1)
            p = decoder(u, tau_sel=tau_sel, tau_sign=tau_sign, hard=False)
            fake = torch.bernoulli(p)
            fake_ste = fake + p - p.detach()
            d_fake, aux_fake = disc(fake_ste)
            if args.gan_loss == "hinge":
                g_loss = -d_fake.mean()
            else:
                g_loss = F.binary_cross_entropy_with_logits(
                    d_fake, torch.ones_like(d_fake)
                )
            g_loss = g_loss + args.aux_weight * F.cross_entropy(aux_fake, y_fake)
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()
            for param in disc.parameters():
                param.requires_grad_(True)

            ema_update(ema, decoder, 0.999)
            d_total += float(d_loss.detach())
            g_total += float(g_loss.detach())
            steps += 1

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            metrics, samples, _ = evaluate(ema, test_x, test_y, judge, args, device)
            print(
                f"  epoch {epoch + 1:3d}/{args.epochs}: d {d_total / max(1, len(train_x) // batch):.3f} "
                f"g {g_total / max(1, len(train_x) // batch):.3f} "
                f"judge {metrics['sample_judge'] * 100:5.2f}% "
                f"div {metrics['sample_diversity']:.3f}/{metrics['real_diversity']:.3f} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
            save_grid(
                os.path.join(args.samples_dir, f"{args.tag}_gan_epoch{epoch + 1:03d}.png"),
                samples,
                CLASSES,
                args.samples_per_class,
                args.size,
            )
    return ema, steps


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["vae", "ae", "gan"], default="vae")
    parser.add_argument("--decoder", choices=["cnf", "mlp", "shared"], default="cnf")
    parser.add_argument("--size", type=int, default=14)
    parser.add_argument("--latent", type=int, default=32)
    parser.add_argument("--cnf-m", type=int, default=8, help="clauses per pixel")
    parser.add_argument("--cnf-k", type=int, default=4, help="literals per clause")
    parser.add_argument("--logic", default="cnf", choices=["cnf", "dnf"])
    parser.add_argument("--selection", default="topk", choices=["topk", "dense"])
    parser.add_argument("--or-form", default="product", choices=["product", "sum", "max", "min", "product_mean"])
    parser.add_argument("--and-form", default="geomean", choices=["geomean", "product_mean", "mean", "product"])
    parser.add_argument("--hidden", type=int, default=16, help="per-pixel MLP hidden width")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.05, help="KL weight in VAE mode")
    parser.add_argument("--aux-weight", type=float, default=1.0, help="ACGAN class loss weight")
    parser.add_argument("--gan-loss", default="hinge", choices=["hinge", "bce"])
    parser.add_argument("--forest", type=int, default=1, help="number of independent decoders to average")
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--test", type=int, default=2000)
    parser.add_argument("--data-root", default="/tmp/mnist")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples-per-class", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--tau-sel-start", type=float, default=1.0)
    parser.add_argument("--tau-sel-end", type=float, default=0.1)
    parser.add_argument("--tau-sign-start", type=float, default=1.0)
    parser.add_argument("--tau-sign-end", type=float, default=0.3)
    parser.add_argument("--judge-epochs", type=int, default=3)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--out", default="experiments/soft_cnf/generation_results.jsonl")
    parser.add_argument("--samples-dir", default="experiments/soft_cnf/samples")
    return parser.parse_args()


def main():
    args = parse()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.pixels = args.size * args.size
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(
        f"mode={args.mode} decoder={args.decoder} size={args.size} latent={args.latent} "
        f"pixels={args.pixels} device={device}",
        flush=True,
    )
    (train_x, train_y), (test_x, test_y) = load_mnist(
        args.size, args.train, args.test, root=args.data_root
    )
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(f"train {tuple(train_x.shape)} test {tuple(test_x.shape)} ink {train_x.mean():.3f}", flush=True)

    judge = None
    if not args.skip_judge:
        judge_path = os.path.join(
            args.samples_dir, f"judge_{args.size}_{args.train}_{args.seed}.pt"
        )
        if os.path.exists(judge_path):
            judge = Judge(args.size).to(device)
            judge.load_state_dict(torch.load(judge_path, map_location=device))
            judge.eval()
            print(f"loaded judge from {judge_path}", flush=True)
        else:
            judge = train_judge(
                train_x, train_y, test_x, test_y, args.size, device, args.judge_epochs
            )
            torch.save(judge.state_dict(), judge_path)

    inputs = args.latent + CLASSES
    decoder = make_decoder(
        args.decoder,
        args.pixels,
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

    encoder = None
    if args.mode in ("vae", "ae"):
        encoder = Encoder(args.size, args.latent).to(device)
        print(f"encoder params: {sum(p.numel() for p in encoder.parameters()):,}", flush=True)
        old_beta = args.beta
        if args.mode == "ae":
            args.beta = 0.0
        steps = train_vae(decoder, encoder, train_x, train_y, test_x, test_y, judge, args, device)
        args.beta = old_beta
        eval_decoder = decoder
    else:
        eval_decoder, steps = train_gan(decoder, train_x, train_y, test_x, test_y, judge, args, device)

    metrics, samples, recon = evaluate(eval_decoder, test_x, test_y, judge, args, device, encoder=encoder)
    tag_prefix = f"{args.tag}_{args.mode}_{args.decoder}"
    save_grid(os.path.join(args.samples_dir, f"{tag_prefix}_samples.png"), samples, CLASSES, args.samples_per_class, args.size)
    if recon is not None:
        save_grid(os.path.join(args.samples_dir, f"{tag_prefix}_recon.png"), recon[: CLASSES * args.samples_per_class], CLASSES, args.samples_per_class, args.size)
    save_grid(os.path.join(args.samples_dir, f"{tag_prefix}_real.png"), test_x[: CLASSES * args.samples_per_class], CLASSES, args.samples_per_class, args.size)

    row = dict(
        tag=args.tag,
        mode=args.mode,
        decoder=args.decoder,
        seed=args.seed,
        size=args.size,
        latent=args.latent,
        cnf_m=args.cnf_m if args.decoder == "cnf" else None,
        cnf_k=args.cnf_k if args.decoder == "cnf" else None,
        logic=args.logic if args.decoder == "cnf" else None,
        selection=args.selection if args.decoder == "cnf" else None,
        or_form=args.or_form if args.decoder == "cnf" else None,
        forest=args.forest,
        gan_loss=args.gan_loss if args.mode == "gan" else None,
        hidden=args.hidden,
        epochs=args.epochs,
        steps=steps,
        decoder_params=decoder.param_count(),
        beta=args.beta if args.mode == "vae" else None,
        **metrics,
    )
    with open(args.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    main()
