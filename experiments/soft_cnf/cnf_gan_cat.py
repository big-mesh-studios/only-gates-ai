#!/usr/bin/env python3
"""Train a soft-CNF latent GAN on 24x24 QuickDraw cat sketches.

This reuses the machinery in ``cnf_gan_demo.py`` (autoencoder, efficient CNF
field, latent GAN, export) but swaps in a QuickDraw stroke rasteriser and a
single "cat" class.  The result is exported in the same ``model.json`` /
``weights.bin`` format, so the web demo can load it with the same C/WASM path.

Usage on Colab::

    colab upload -s cnfgan experiments/soft_cnf/cnf_gan_cat.py /content/cnf_gan_cat.py
    colab upload -s cnfgan experiments/soft_cnf/cnf_gan_demo.py /content/cnf_gan_demo.py
    colab upload -s cnfgan experiments/soft_cnf/cnf_generate.py /content/cnf_generate.py
    colab exec -s cnfgan -f experiments/soft_cnf/cnf_gan_cat.py \
      --env ARGS='["--size","24","--latent","64"]' --timeout 9000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, "/content")
_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/content"
sys.path.insert(0, _here)

import cnf_generate as g  # noqa: E402
import cnf_gan_demo as D  # noqa: E402

# Single-class problem: patch the shared module's class count.
D.CLASSES = 1
g.CLASSES = 1
CLASSES = 1

QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/cat.ndjson"


def rasterize_drawing(drawing, size: int, margin: int = 2) -> np.ndarray:
    """Rasterise a QuickDraw stroke list to a binary (size, size) array."""
    xs = [x for stroke in drawing for x in stroke[0]]
    ys = [y for stroke in drawing for y in stroke[1]]
    if not xs:
        return np.zeros((size, size), dtype=np.float32)
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    span = max(maxx - minx, maxy - miny, 1)
    scale = (size - 2 * margin) / span
    offx = margin - minx * scale
    offy = margin - miny * scale

    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for stroke in drawing:
        pts = [
            (x * scale + offx, y * scale + offy)
            for x, y in zip(stroke[0], stroke[1])
        ]
        if len(pts) == 1:
            x, y = pts[0]
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=255)
        else:
            draw.line(pts, fill=255, width=2, joint="curve")
    arr = (np.asarray(img, dtype=np.float32) > 127).astype(np.float32)
    return arr


def load_quickdraw(size: int, train_limit: int, test_limit: int, path: str):
    if not os.path.exists(path):
        print(f"downloading {QUICKDRAW_URL}", flush=True)
        urllib.request.urlretrieve(QUICKDRAW_URL, path)

    train_x, test_x = [], []
    total_needed = train_limit + test_limit
    collected = 0
    with open(path, "r") as f:
        for line in f:
            if collected >= total_needed:
                break
            obj = json.loads(line)
            if not obj.get("recognized", True):
                continue
            arr = rasterize_drawing(obj["drawing"], size)
            if arr.mean() < 0.01:
                continue
            if collected < train_limit:
                train_x.append(arr.flatten())
            else:
                test_x.append(arr.flatten())
            collected += 1
    train_x = torch.tensor(np.stack(train_x), dtype=torch.float32)
    test_x = torch.tensor(np.stack(test_x), dtype=torch.float32)
    train_y = torch.zeros(len(train_x), dtype=torch.long)
    test_y = torch.zeros(len(test_x), dtype=torch.long)
    return (train_x, train_y), (test_x, test_y)


def class_labels(count: int, per_class: int, device):
    return torch.zeros(count, device=device, dtype=torch.long)


def eval_codes_cat(dec, codes, labels, size, tag, samples_dir, per_class=10):
    p = D.decode(dec, codes, labels)
    samples = (p > 0.5).float()
    ink = float(samples.mean())
    div = float(
        sum(g.pairwise_iou(samples[labels == c]) for c in range(CLASSES)) / CLASSES
    ) if CLASSES > 1 else float(g.pairwise_iou(samples))
    unique = int(len(torch.unique(codes.round(), dim=0)))
    g.save_grid(
        os.path.join(samples_dir, f"{tag}.png"),
        samples,
        1,
        per_class,
        size,
    )
    return dict(ink=ink, diversity=div, unique_codes=unique)


def train_gan_cat(gen, disc, codes, labels, dec, args, device, samples_dir):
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
            y_fake = torch.zeros(b, device=device, dtype=torch.long)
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
            y_fake = torch.zeros(b, device=device, dtype=torch.long)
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
                labels_eval = torch.zeros(
                    CLASSES * args.eval_per_class, device=device, dtype=torch.long
                )
                z = torch.randn(len(labels_eval), args.noise, device=device)
                p = torch.sigmoid(ema(z, labels_eval))
                sample_codes = torch.bernoulli(p)
                metrics = eval_codes_cat(
                    dec,
                    sample_codes,
                    labels_eval,
                    args.size,
                    f"{args.tag}_gan_epoch{epoch + 1:03d}",
                    samples_dir,
                    args.eval_per_class,
                )
            gen.train()
            score = metrics["diversity"] * min(1.0, metrics["unique_codes"] / 100.0)
            print(
                f"  gan epoch {epoch + 1:3d}/{args.gan_epochs}: d "
                f"{d_total / steps_per_epoch:.3f} g "
                f"{g_total / steps_per_epoch:.3f} ink {metrics['ink']:.3f} "
                f"div {metrics['diversity']:.3f} unique {metrics['unique_codes']} "
                f"score {score:.3f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(ema.state_dict())
    if best_state is not None:
        ema.load_state_dict(best_state)
    print(f"  best GAN score {best_score:.3f}", flush=True)
    return ema, best_score


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--noise", type=int, default=64)
    p.add_argument("--train", type=int, default=30000)
    p.add_argument("--test", type=int, default=3000)
    p.add_argument("--ae-epochs", type=int, default=40)
    p.add_argument("--ae-batch", type=int, default=256)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--decoder-epochs", type=int, default=100)
    p.add_argument("--decoder-batch", type=int, default=64)
    p.add_argument("--decoder-lr", type=float, default=1e-2)
    p.add_argument("--cnf-m", type=int, default=64)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--and-form", default="product_mean", choices=["geomean", "product", "product_mean", "mean"])
    p.add_argument("--and-blend", type=float, default=0.5)
    p.add_argument("--gan-epochs", type=int, default=300)
    p.add_argument("--gan-batch", type=int, default=256)
    p.add_argument("--gan-lr", type=float, default=2e-4)
    p.add_argument("--gen-hidden", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="cnfgancat")
    p.add_argument("--work-dir", default="/content/cnf_cat_work")
    p.add_argument("--out-dir", default="/content/cnf_cat_export")
    p.add_argument("--samples-dir", default="/content/cnf_cat_samples")
    p.add_argument("--data-path", default="/content/cat.ndjson")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_gan_cat.py"] + json.loads(os.environ["ARGS"])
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

    (train_x, train_y), (test_x, test_y) = load_quickdraw(
        args.size, args.train, args.test, args.data_path
    )
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(
        f"train {tuple(train_x.shape)} test {tuple(test_x.shape)} "
        f"ink {train_x.mean():.3f}",
        flush=True,
    )

    ae_cache = os.path.join(
        args.work_dir,
        f"ae_{args.size}_{args.latent}_{args.train}_{args.ae_epochs}.pt",
    )
    class DeepEncoder(nn.Module):
        def __init__(self, size, latent):
            super().__init__()
            self.size = size
            self.conv1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
            self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
            self.fc = nn.Linear(128 * 4 * 4, 256)
            self.out = nn.Linear(256, latent)

        def forward(self, x):
            h = x.reshape(-1, 1, self.size, self.size)
            h = F.relu(self.conv1(h))
            h = F.relu(self.conv2(h))
            h = F.relu(self.conv3(h))
            h = F.adaptive_avg_pool2d(h, (4, 4)).flatten(1)
            h = F.relu(self.fc(h))
            return self.out(h)

    enc = DeepEncoder(args.size, args.latent).to(device)
    ae_dec = g.SharedMLP(pixels, inputs, args.hidden).to(device)
    if os.path.exists(ae_cache):
        blob = torch.load(ae_cache, map_location=device)
        enc.load_state_dict(blob["enc"])
        ae_dec.load_state_dict(blob["dec"])
        train_codes = blob["train_codes"].to(device)
        test_codes = blob["test_codes"].to(device)
        print(f"loaded cached autoencoder from {ae_cache}", flush=True)
    else:
        D.train_ae(enc, ae_dec, train_x, train_y, args, device)
        train_codes = D.encode(enc, train_x)
        test_codes = D.encode(enc, test_x)
        torch.save(
            dict(
                enc=enc.state_dict(),
                dec=ae_dec.state_dict(),
                train_codes=train_codes.cpu(),
                test_codes=test_codes.cpu(),
            ),
            ae_cache,
        )

    with torch.no_grad():
        ae_recon = (D.decode(ae_dec, test_codes, test_y) > 0.5).float()
        ae_iou = float(g.iou(ae_recon, test_x).mean())
        ae_ink = float(ae_recon.mean())
    print(f"  ae-mlp: recon IoU {ae_iou:.3f} ink {ae_ink:.3f}", flush=True)

    dec_cache = os.path.join(
        args.work_dir,
        f"decoder_{args.size}_{args.latent}_{args.cnf_m}_{args.decoder_epochs}.pt",
    )
    dec = D.EfficientCNFDecoder(pixels, inputs, args.cnf_m, args.cnf_k, and_form=args.and_form, and_blend=args.and_blend).to(device)
    print(f"decoder params: {dec.param_count():,}", flush=True)
    if os.path.exists(dec_cache):
        dec.load_state_dict(torch.load(dec_cache, map_location=device))
        print(f"loaded cached decoder from {dec_cache}", flush=True)
    else:
        D.train_decoder(dec, train_codes, train_y, train_x, args, device)
        torch.save(dec.state_dict(), dec_cache)

    with torch.no_grad():
        cnf_recon = (D.decode(dec, test_codes, test_y) > 0.5).float()
        cnf_iou = float(g.iou(cnf_recon, test_x).mean())
        cnf_ink = float(cnf_recon.mean())
    print(f"  cnf-soft: recon IoU {cnf_iou:.3f} ink {cnf_ink:.3f}", flush=True)
    order = torch.argsort(test_y)
    with torch.no_grad():
        recon = (D.decode(dec, test_codes[order], test_y[order]) > 0.5).float()
        g.save_grid(
            os.path.join(args.samples_dir, f"{args.tag}_recon.png"),
            recon[: 1 * 10],
            1,
            10,
            args.size,
        )

    gen = D.CodeGenerator(args.latent, args.noise, args.gen_hidden).to(device)
    disc = D.CodeDiscriminator(args.latent, args.gen_hidden).to(device)
    gen, best = train_gan_cat(
        gen, disc, train_codes, train_y, dec, args, device, args.samples_dir
    )
    gen_path = os.path.join(args.work_dir, f"gen_{args.tag}.pt")
    torch.save(dict(gen=gen.state_dict(), metrics=dict(score=best)), gen_path)

    with torch.no_grad():
        labels_eval = torch.zeros(CLASSES * args.eval_per_class, device=device, dtype=torch.long)
        z = torch.randn(len(labels_eval), args.noise, device=device)
        codes = torch.bernoulli(torch.sigmoid(gen(z, labels_eval)))
        gan_metrics = eval_codes_cat(
            dec,
            codes,
            labels_eval,
            args.size,
            f"{args.tag}_gan_final",
            args.samples_dir,
            args.eval_per_class,
        )
    print(f"  final GAN samples: {gan_metrics}", flush=True)

    metrics = dict(
        ae=dict(iou=ae_iou, ink=ae_ink),
        decoder=dict(iou=cnf_iou, ink=cnf_ink),
        gan=gan_metrics,
    )
    D.export_web(gen, dec, metrics, args, args.out_dir)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
