#!/usr/bin/env python3
"""GAN on QuickDraw cat sketches with a soft-CNF discriminator.

The generator is a plain MLP; the discriminator is a single soft-CNF formula
over the 784 flattened pixels.  This tests the layer where it is strongest
(binary classification) instead of asking it to be a decoder.
"""

from __future__ import annotations

import argparse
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
    return train_x, test_x


class Generator(nn.Module):
    def __init__(self, noise=128, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--train", type=int, default=20000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--noise", type=int, default=128)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--cnf-m", type=int, default=32)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="cnfgancatdisc")
    p.add_argument("--out-dir", default="/content/cnf_cat_disc_export")
    p.add_argument("--samples-dir", default="/content/cnf_cat_disc_samples")
    p.add_argument("--data-path", default="/content/cat.ndjson")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_gan_cat_disc.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)
    pixels = args.size * args.size

    train_x, test_x = load_quickdraw(args.size, args.train, args.test, args.data_path)
    train_x, test_x = train_x.to(device), test_x.to(device)
    print(f"device={device} train={tuple(train_x.shape)} ink={train_x.mean():.3f}", flush=True)

    # Discriminator: single soft-CNF over flattened pixels.
    disc = D.EfficientCNFDecoder(1, pixels, args.cnf_m, args.cnf_k).to(device)
    print(f"disc params: {disc.param_count():,}", flush=True)
    gen = Generator(args.noise, args.hidden).to(device)
    print(f"gen params: {sum(p.numel() for p in gen.parameters()):,}", flush=True)

    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))

    for epoch in range(args.epochs):
        gen.train()
        disc.train()
        perm = torch.randperm(len(train_x), device=device)
        d_total = g_total = 0.0
        for start in range(0, len(train_x), args.batch):
            idx = perm[start : start + args.batch]
            real = train_x[idx]
            b = len(real)

            # discriminator step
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

            # generator step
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

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            gen.eval()
            with torch.no_grad():
                z = torch.randn(100, args.noise, device=device)
                samples = gen(z)
            g.save_grid(
                os.path.join(args.samples_dir, f"{args.tag}_epoch{epoch + 1:03d}.png"),
                samples,
                10,
                10,
                args.size,
            )
            print(
                f"  epoch {epoch + 1:3d}/{args.epochs}: d "
                f"{d_total / max(1, len(train_x) // args.batch):.3f} g "
                f"{g_total / max(1, len(train_x) // args.batch):.3f}",
                flush=True,
            )

    # Save generator weights
    torch.save(gen.state_dict(), os.path.join(args.out_dir, "generator.pt"))
    print(f"saved generator to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
