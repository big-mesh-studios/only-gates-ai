#!/usr/bin/env python3
"""VQ-codebook soft-CNF latent GAN on QuickDraw cat sketches (28x28).

Instead of a dense 48-bit latent, the encoder produces a 64-dim vector that is
quantised to one of 128 codebook entries.  Each code is seen ~230 times, which
is the regime the soft-CNF decoder handles well.  The latent GAN then generates
codebook indices.

Exported in the same model.json / weights.bin format, with a `codebook` block so
the web demo can load it with the same C/WASM path.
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
CODEBOOK_SIZE = 128
CODE_DIM = 64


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


class VQEncoder(nn.Module):
    def __init__(self, size, code_dim):
        super().__init__()
        self.size = size
        self.conv1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.fc = nn.Linear(64 * 4 * 4 if size >= 16 else 64 * 2 * 2, 128)
        self.out = nn.Linear(128, code_dim)

    def forward(self, x):
        h = x.reshape(-1, 1, self.size, self.size)
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))
        h = F.adaptive_avg_pool2d(h, (4, 4)).flatten(1)
        h = F.relu(self.fc(h))
        return self.out(h)


class VQ(nn.Module):
    def __init__(self, k, dim, beta=0.25):
        super().__init__()
        self.k = k
        self.dim = dim
        self.beta = beta
        self.codebook = nn.Parameter(torch.randn(k, dim) * 0.1)

    def forward(self, z):
        # z: (B, dim)
        dist = (z.unsqueeze(1) - self.codebook.unsqueeze(0)).pow(2).sum(-1)
        idx = dist.argmin(dim=1)
        z_q = self.codebook[idx]
        # straight-through
        z_q_st = z + (z_q - z).detach()
        # losses
        codebook_loss = F.mse_loss(z_q, z.detach())
        commitment_loss = F.mse_loss(z, z_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss
        return z_q_st, idx, vq_loss


def train_vq_ae(enc, vq, dec, x, y, args, device):
    opt = torch.optim.Adam(
        list(enc.parameters()) + list(vq.parameters()) + list(dec.parameters()),
        lr=args.ae_lr,
    )
    n = len(x)
    for epoch in range(args.ae_epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, args.ae_batch):
            idx = perm[start : start + args.ae_batch]
            xb, yb = x[idx], y[idx]
            z = enc(xb)
            z_q, _, vq_loss = vq(z)
            u = torch.cat([z_q, F.one_hot(yb, CLASSES).float()], dim=1)
            p = dec(u)
            rec = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), xb)
            loss = rec + vq_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        print(
            f"  vq-ae epoch {epoch + 1:3d}/{args.ae_epochs}: loss "
            f"{total / max(1, n // args.ae_batch):.4f}",
            flush=True,
        )
    return enc, vq, dec


@torch.no_grad()
def encode_vq(enc, vq, x):
    z = enc(x)
    _, idx, _ = vq(z)
    return vq.codebook[idx].detach()


def train_gan_vq(gen, disc, codes, labels, dec, codebook, args, device, samples_dir):
    latent = codes.shape[1]
    k = codebook.shape[0]
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.gan_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.gan_lr, betas=(0.5, 0.999))
    ema = copy.deepcopy(gen).to(device)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()

    n = len(codes)
    # real code indices
    # map each real code vector to its codebook index
    dist = (codes.unsqueeze(1) - codebook.unsqueeze(0)).pow(2).sum(-1)
    real_idx = dist.argmin(dim=1)

    steps_per_epoch = max(1, n // args.gan_batch)
    best_score = -1.0
    best_state = None
    for epoch in range(args.gan_epochs):
        perm = torch.randperm(n, device=device)
        d_total = g_total = 0.0
        for start in range(0, n, args.gan_batch):
            idx = perm[start : start + args.gan_batch]
            real_codes = codes[idx]
            y_real = labels[idx]
            b = len(real_codes)

            # discriminator
            z = torch.randn(b, args.noise, device=device)
            y_fake = torch.zeros(b, device=device, dtype=torch.long)
            logits = gen(z, y_fake)
            fake_i = torch.multinomial(torch.softmax(logits, dim=1), 1).squeeze(1)
            fake_codes = codebook[fake_i].detach()
            d_real = disc(real_codes, y_real)
            d_fake = disc(fake_codes, y_fake)
            d_loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # generator
            for param in disc.parameters():
                param.requires_grad_(False)
            z = torch.randn(b, args.noise, device=device)
            y_fake = torch.zeros(b, device=device, dtype=torch.long)
            logits = gen(z, y_fake)
            fake_i = torch.multinomial(torch.softmax(logits, dim=1), 1).squeeze(1)
            fake_codes = codebook[fake_i]
            # straight-through for gradient: use softmax-weighted codebook
            weights = torch.softmax(logits, dim=1)
            fake_codes_st = weights @ codebook
            g_loss = -disc(fake_codes_st, y_fake).mean()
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
                labels_eval = torch.zeros(CLASSES * args.eval_per_class, device=device, dtype=torch.long)
                z = torch.randn(len(labels_eval), args.noise, device=device)
                logits = ema(z, labels_eval)
                fake_i = logits.argmax(dim=1)
                sample_codes = codebook[fake_i]
                p = D.decode(dec, sample_codes, labels_eval)
                samples = (p > 0.5).float()
                ink = float(samples.mean())
                div = float(g.pairwise_iou(samples))
                unique = int(len(torch.unique(fake_i)))
            gen.train()
            score = div * min(1.0, unique / max(1, args.eval_per_class))
            print(
                f"  gan epoch {epoch + 1:3d}/{args.gan_epochs}: d "
                f"{d_total / steps_per_epoch:.3f} g "
                f"{g_total / steps_per_epoch:.3f} ink {ink:.3f} "
                f"div {div:.3f} unique {unique} score {score:.3f}",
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
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--code-dim", type=int, default=CODE_DIM)
    p.add_argument("--codebook", type=int, default=CODEBOOK_SIZE)
    p.add_argument("--noise", type=int, default=64)
    p.add_argument("--train", type=int, default=30000)
    p.add_argument("--test", type=int, default=3000)
    p.add_argument("--ae-epochs", type=int, default=60)
    p.add_argument("--ae-batch", type=int, default=256)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--decoder-epochs", type=int, default=100)
    p.add_argument("--decoder-batch", type=int, default=64)
    p.add_argument("--decoder-lr", type=float, default=1e-2)
    p.add_argument("--cnf-m", type=int, default=32)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--gan-epochs", type=int, default=300)
    p.add_argument("--gan-batch", type=int, default=256)
    p.add_argument("--gan-lr", type=float, default=2e-4)
    p.add_argument("--gen-hidden", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="cnfgancatvq")
    p.add_argument("--work-dir", default="/content/cnf_cat_vq_work")
    p.add_argument("--out-dir", default="/content/cnf_cat_vq_export")
    p.add_argument("--samples-dir", default="/content/cnf_cat_vq_samples")
    p.add_argument("--data-path", default="/content/cat.ndjson")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_gan_cat_vq.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    pixels = args.size * args.size
    code_dim = args.code_dim
    K = args.codebook
    inputs = code_dim + CLASSES
    print(
        f"device={device} size={args.size} code_dim={code_dim} K={K} "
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

    # VQ autoencoder
    ae_cache = os.path.join(
        args.work_dir,
        f"vqae_{args.size}_{code_dim}_{K}_{args.train}_{args.ae_epochs}.pt",
    )
    enc = VQEncoder(args.size, code_dim).to(device)
    vq = VQ(K, code_dim).to(device)
    ae_dec = g.SharedMLP(pixels, inputs, args.hidden).to(device)
    if os.path.exists(ae_cache):
        blob = torch.load(ae_cache, map_location=device)
        enc.load_state_dict(blob["enc"])
        vq.load_state_dict(blob["vq"])
        ae_dec.load_state_dict(blob["dec"])
        train_codes = blob["train_codes"].to(device)
        test_codes = blob["test_codes"].to(device)
        print(f"loaded cached vq-ae from {ae_cache}", flush=True)
    else:
        train_vq_ae(enc, vq, ae_dec, train_x, train_y, args, device)
        train_codes = encode_vq(enc, vq, train_x)
        test_codes = encode_vq(enc, vq, test_x)
        torch.save(
            dict(
                enc=enc.state_dict(),
                vq=vq.state_dict(),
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

    # CNF decoder on frozen codes
    dec_cache = os.path.join(
        args.work_dir,
        f"decoder_{args.size}_{code_dim}_{K}_{args.cnf_m}_{args.decoder_epochs}.pt",
    )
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

    class CodeGeneratorVQ(nn.Module):
        def __init__(self, k, noise, hidden, classes=CLASSES):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(noise + classes, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, k),
            )

        def forward(self, z, y):
            return self.net(torch.cat([z, F.one_hot(y, CLASSES).float()], dim=1))

    gen = CodeGeneratorVQ(K, args.noise, args.gen_hidden).to(device)
    disc = D.CodeDiscriminator(code_dim, args.gen_hidden).to(device)
    # adapt discriminator input to code_dim
    gen, best = train_gan_vq(
        gen, disc, train_codes, train_y, dec, vq.codebook.detach(), args, device, args.samples_dir
    )
    gen_path = os.path.join(args.work_dir, f"gen_{args.tag}.pt")
    torch.save(dict(gen=gen.state_dict(), metrics=dict(score=best)), gen_path)

    with torch.no_grad():
        labels_eval = torch.zeros(CLASSES * args.eval_per_class, device=device, dtype=torch.long)
        z = torch.randn(len(labels_eval), args.noise, device=device)
        logits = gen(z, labels_eval)
        fake_i = logits.argmax(dim=1)
        sample_codes = vq.codebook[fake_i]
        p = D.decode(dec, sample_codes, labels_eval)
        samples = (p > 0.5).float()
        ink = float(samples.mean())
        div = float(g.pairwise_iou(samples))
        unique = int(len(torch.unique(fake_i)))
        g.save_grid(
            os.path.join(args.samples_dir, f"{args.tag}_gan_final.png"),
            samples,
            1,
            args.eval_per_class,
            args.size,
        )
    print(f"  final GAN: ink {ink:.3f} div {div:.3f} unique {unique}", flush=True)
    gan_metrics = dict(ink=ink, diversity=div, unique_codes=unique)

    metrics = dict(
        ae=dict(iou=ae_iou, ink=ae_ink),
        decoder=dict(iou=cnf_iou, ink=cnf_ink),
        gan=gan_metrics,
        codebook=dict(size=K, dim=code_dim),
    )

    # Export with codebook
    os.makedirs(args.out_dir, exist_ok=True)
    # generator weights: gen is Sequential, state keys 0.weight,0.bias,2.weight,2.bias,4.weight,4.bias
    state = gen.state_dict()
    pieces = []
    for name in ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"):
        pieces.append(state[name].detach().cpu().float().numpy())
    pieces.append(vq.codebook.detach().cpu().float().numpy())
    pieces.append(dec.sel.detach().cpu().float().numpy())
    pieces.append(dec.sign.detach().cpu().float().numpy())
    flat = np.concatenate([p.reshape(-1) for p in pieces]).astype("<f4")
    flat.tofile(os.path.join(args.out_dir, "weights.bin"))

    meta = {
        "format": "only-gates-soft-cnf-gan",
        "version": 2,
        "size": args.size,
        "pixels": pixels,
        "latent": code_dim,
        "classes": CLASSES,
        "codebook": {"size": K, "dim": code_dim},
        "generator": {
            "noise": args.noise,
            "hidden": args.gen_hidden,
            "inputs": args.noise + CLASSES,
            "outputs": K,
        },
        "decoder": {
            "m": args.cnf_m,
            "k": args.cnf_k,
            "inputs": code_dim + CLASSES,
            "selection": "dense",
            "andForm": "geomean",
            "orForm": "product",
            "tauSel": 0.1,
            "tauSign": 0.3,
            "softOutput": True,
        },
        "parameterCount": int(flat.size),
        "weights": "weights.bin",
        "metrics": metrics,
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
            "name": "soft-cnf-cat",
            "source": "QuickDraw cat sketches, VQ codebook latent.",
            "license": "QuickDraw-derived weights produced by this repository.",
        },
    }
    with open(os.path.join(args.out_dir, "model.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"  exported {flat.size:,} float32 weights to {args.out_dir}", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
