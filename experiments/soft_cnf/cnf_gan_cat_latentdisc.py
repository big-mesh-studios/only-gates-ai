#!/usr/bin/env python3
"""Latent-space GAN on QuickDraw cats with a soft-CNF discriminator.

The autoencoder and CNF decoder are the same as cnf_gan_cat.py.  The latent
GAN's discriminator is a single soft-CNF formula over the latent code (not
pixels), testing the layer's classification strength on a small input space.
"""

from __future__ import annotations

import argparse
import copy
import json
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

CLASSES = 1
D.CLASSES = 1
g.CLASSES = 1

QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/cat.ndjson"


def rasterize_drawing(drawing, size, margin=2):
    xs = [x for s in drawing for x in s[0]]
    ys = [y for s in drawing for y in s[1]]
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
    for s in drawing:
        pts = [(x * scale + offx, y * scale + offy) for x, y in zip(s[0], s[1])]
        if len(pts) == 1:
            x, y = pts[0]
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=255)
        else:
            draw.line(pts, fill=255, width=2, joint="curve")
    return (np.asarray(img, dtype=np.float32) > 127).astype(np.float32)


def load_quickdraw(size, train_limit, test_limit, path):
    if not os.path.exists(path):
        print(f"downloading {QUICKDRAW_URL}", flush=True)
        urllib.request.urlretrieve(QUICKDRAW_URL, path)
    train_x, test_x = [], []
    collected = 0
    needed = train_limit + test_limit
    with open(path, "r") as f:
        for line in f:
            if collected >= needed:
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


def class_labels(count, per_class, device):
    return torch.zeros(count, device=device, dtype=torch.long)


def eval_codes_cat(dec, codes, labels, size, tag, samples_dir, per_class=10):
    p = D.decode(dec, codes, labels)
    samples = (p > 0.5).float()
    ink = float(samples.mean())
    div = float(g.pairwise_iou(samples))
    unique = int(len(torch.unique(codes.round(), dim=0)))
    g.save_grid(os.path.join(samples_dir, f"{tag}.png"), samples, 1, per_class, size)
    return dict(ink=ink, diversity=div, unique_codes=unique)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--latent", type=int, default=48)
    p.add_argument("--noise", type=int, default=48)
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--ae-epochs", type=int, default=40)
    p.add_argument("--ae-batch", type=int, default=256)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--decoder-epochs", type=int, default=80)
    p.add_argument("--decoder-batch", type=int, default=64)
    p.add_argument("--decoder-lr", type=float, default=1e-2)
    p.add_argument("--cnf-m", type=int, default=16)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--gan-epochs", type=int, default=200)
    p.add_argument("--gan-batch", type=int, default=256)
    p.add_argument("--gan-lr", type=float, default=2e-4)
    p.add_argument("--gen-hidden", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="cnfgancatlatent")
    p.add_argument("--work-dir", default="/content/cnf_cat_latent_work")
    p.add_argument("--out-dir", default="/content/cnf_cat_latent_export")
    p.add_argument("--samples-dir", default="/content/cnf_cat_latent_samples")
    p.add_argument("--data-path", default="/content/cat.ndjson")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_gan_cat_latentdisc.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    pixels = args.size * args.size
    inputs = args.latent + CLASSES

    (train_x, train_y), (test_x, test_y) = load_quickdraw(
        args.size, args.train, args.test, args.data_path
    )
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(f"device={device} train={tuple(train_x.shape)} ink={train_x.mean():.3f}", flush=True)

    # Autoencoder
    ae_cache = os.path.join(args.work_dir, f"ae_{args.size}_{args.latent}_{args.train}.pt")
    enc = g.Encoder(args.size, args.latent).to(device)
    ae_dec = g.SharedMLP(pixels, inputs, args.hidden).to(device)
    if os.path.exists(ae_cache):
        blob = torch.load(ae_cache, map_location=device)
        enc.load_state_dict(blob["enc"])
        ae_dec.load_state_dict(blob["dec"])
        train_codes = blob["train_codes"].to(device)
        test_codes = blob["test_codes"].to(device)
        print(f"loaded cached ae from {ae_cache}", flush=True)
    else:
        D.train_ae(enc, ae_dec, train_x, train_y, args, device)
        train_codes = D.encode(enc, train_x)
        test_codes = D.encode(enc, test_x)
        torch.save(dict(enc=enc.state_dict(), dec=ae_dec.state_dict(),
                        train_codes=train_codes.cpu(), test_codes=test_codes.cpu()), ae_cache)

    with torch.no_grad():
        ae_recon = (D.decode(ae_dec, test_codes, test_y) > 0.5).float()
        ae_iou = float(g.iou(ae_recon, test_x).mean())
    print(f"  ae-mlp: recon IoU {ae_iou:.3f}", flush=True)

    # CNF decoder on frozen codes
    dec_cache = os.path.join(args.work_dir, f"decoder_{args.size}_{args.latent}_{args.cnf_m}.pt")
    dec = D.EfficientCNFDecoder(pixels, inputs, args.cnf_m, args.cnf_k).to(device)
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
    print(f"  cnf-soft: recon IoU {cnf_iou:.3f}", flush=True)

    # Latent GAN with CNF discriminator
    latent = args.latent
    gen = nn.Sequential(
        nn.Linear(args.noise, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, latent),
    ).to(device)
    # discriminator: single CNF over latent dim
    disc = D.EfficientCNFDecoder(1, latent, args.cnf_m, args.cnf_k).to(device)
    print(f"gen params: {sum(p.numel() for p in gen.parameters()):,} disc: {disc.param_count():,}", flush=True)

    opt_g = torch.optim.Adam(gen.parameters(), lr=args.gan_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.gan_lr, betas=(0.5, 0.999))

    n = len(train_codes)
    for epoch in range(args.gan_epochs):
        perm = torch.randperm(n, device=device)
        d_total = g_total = 0.0
        for start in range(0, n, args.gan_batch):
            idx = perm[start : start + args.gan_batch]
            real = train_codes[idx]
            b = len(real)

            # discriminator
            z = torch.randn(b, args.noise, device=device)
            fake = gen(z).detach()
            d_real = disc(real).squeeze(1)
            d_fake = disc(fake).squeeze(1)
            score_real = 2 * d_real - 1
            score_fake = 2 * d_fake - 1
            d_loss = F.relu(1.0 - score_real).mean() + F.relu(1.0 + score_fake).mean()
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # generator
            for param in disc.parameters():
                param.requires_grad_(False)
            z = torch.randn(b, args.noise, device=device)
            fake = gen(z)
            d_fake = disc(fake).squeeze(1)
            score_fake = 2 * d_fake - 1
            g_loss = -score_fake.mean()
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()
            for param in disc.parameters():
                param.requires_grad_(True)

            d_total += float(d_loss.detach())
            g_total += float(g_loss.detach())

        if (epoch + 1) % args.eval_every == 0 or epoch == args.gan_epochs - 1:
            gen.eval()
            with torch.no_grad():
                labels_eval = torch.zeros(CLASSES * args.eval_per_class, device=device, dtype=torch.long)
                z = torch.randn(len(labels_eval), args.noise, device=device)
                codes = gen(z)
                # quantize to nearest? just use raw
                p = D.decode(dec, codes, labels_eval)
                samples = (p > 0.5).float()
                ink = float(samples.mean())
                div = float(g.pairwise_iou(samples))
                unique = int(len(torch.unique(codes.round(), dim=0)))
            gen.train()
            print(
                f"  gan epoch {epoch + 1:3d}/{args.gan_epochs}: d "
                f"{d_total / max(1, n // args.gan_batch):.3f} g "
                f"{g_total / max(1, n // args.gan_batch):.3f} ink {ink:.3f} "
                f"div {div:.3f} unique {unique}",
                flush=True,
            )
            g.save_grid(
                os.path.join(args.samples_dir, f"{args.tag}_epoch{epoch + 1:03d}.png"),
                samples,
                1,
                args.eval_per_class,
                args.size,
            )

    # Save generator
    torch.save(gen.state_dict(), os.path.join(args.out_dir, "generator.pt"))
    print(f"saved generator to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
