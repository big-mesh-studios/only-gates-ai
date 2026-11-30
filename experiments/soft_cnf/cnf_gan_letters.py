#!/usr/bin/env python3
"""Soft-CNF latent GAN on EMNIST letters (28x28) for a handwriting font demo.

26 uppercase letters, class-conditional 32-bit latent, same recipe as the
digit demo.  Each generated letter is a fresh sample, so repeated letters
look slightly different — like real handwriting.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

sys.path.insert(0, "/content")
_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/content"
sys.path.insert(0, _here)

import cnf_generate as g  # noqa: E402
import cnf_gan_demo as D  # noqa: E402

CLASSES = 26
D.CLASSES = CLASSES
g.CLASSES = CLASSES


def load_emnist(size, train_limit, test_limit, root="/tmp/emnist"):
    transform = transforms.ToTensor()
    train_set = datasets.EMNIST(root, split="letters", train=True, download=True, transform=transform)
    test_set = datasets.EMNIST(root, split="letters", train=False, download=True, transform=transform)

    def pack(dataset, limit):
        total = len(dataset) if limit <= 0 else min(limit, len(dataset))
        images = torch.stack([dataset[i][0] for i in range(total)])
        # EMNIST images are stored transposed relative to MNIST.
        images = images.transpose(2, 3)
        labels = torch.tensor([dataset[i][1] - 1 for i in range(total)])  # 1-indexed
        if size != 28:
            images = F.avg_pool2d(images, 28 // size)
        bits = (images >= 0.25).float().flatten(1)
        return bits, labels

    return pack(train_set, train_limit), pack(test_set, test_limit)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--noise", type=int, default=32)
    p.add_argument("--train", type=int, default=30000)
    p.add_argument("--test", type=int, default=3000)
    p.add_argument("--ae-epochs", type=int, default=30)
    p.add_argument("--ae-batch", type=int, default=256)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--decoder-epochs", type=int, default=80)
    p.add_argument("--decoder-batch", type=int, default=64)
    p.add_argument("--decoder-lr", type=float, default=1e-2)
    p.add_argument("--cnf-m", type=int, default=32)
    p.add_argument("--cnf-k", type=int, default=8)
    p.add_argument("--and-form", default="product_mean", choices=["geomean", "product", "product_mean", "mean"])
    p.add_argument("--and-blend", type=float, default=0.5)
    p.add_argument("--gan-epochs", type=int, default=200)
    p.add_argument("--gan-batch", type=int, default=256)
    p.add_argument("--gan-lr", type=float, default=2e-4)
    p.add_argument("--gen-hidden", type=int, default=128)
    p.add_argument("--judge-epochs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-per-class", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="cnfganletters")
    p.add_argument("--work-dir", default="/content/cnf_letters_work")
    p.add_argument("--out-dir", default="/content/cnf_letters_export")
    p.add_argument("--samples-dir", default="/content/cnf_letters_samples")
    return p.parse_args()


def main():
    if os.environ.get("ARGS"):
        sys.argv = ["cnf_gan_letters.py"] + json.loads(os.environ["ARGS"])
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    pixels = args.size * args.size
    inputs = args.latent + CLASSES
    print(f"device={device} size={args.size} latent={args.latent} classes={CLASSES} pixels={pixels}", flush=True)
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)

    (train_x, train_y), (test_x, test_y) = load_emnist(args.size, args.train, args.test)
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    print(f"train {tuple(train_x.shape)} test {tuple(test_x.shape)} ink {train_x.mean():.3f}", flush=True)

    judge_path = os.path.join(args.samples_dir, f"judge_{args.size}_{args.train}_{args.seed}.pt")
    if os.path.exists(judge_path):
        judge = g.Judge(args.size).to(device)
        judge.load_state_dict(torch.load(judge_path, map_location=device))
        judge.eval()
        print(f"loaded judge from {judge_path}", flush=True)
    else:
        judge = g.train_judge(train_x, train_y, test_x, test_y, args.size, device, args.judge_epochs)
        torch.save(judge.state_dict(), judge_path)

    ae_cache = os.path.join(args.work_dir, f"ae_{args.size}_{args.latent}_{args.train}_{args.ae_epochs}.pt")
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

    ae_metrics = D.evaluate_decoder(ae_dec, test_codes, test_y, test_x, judge, "ae-mlp")

    dec_cache = os.path.join(args.work_dir, f"decoder_{args.size}_{args.latent}_{args.cnf_m}_{args.decoder_epochs}.pt")
    dec = D.EfficientCNFDecoder(pixels, inputs, args.cnf_m, args.cnf_k, and_form=args.and_form, and_blend=args.and_blend).to(device)
    print(f"decoder params: {dec.param_count():,}", flush=True)
    if os.path.exists(dec_cache):
        dec.load_state_dict(torch.load(dec_cache, map_location=device))
        print(f"loaded cached decoder from {dec_cache}", flush=True)
    else:
        D.train_decoder(dec, train_codes, train_y, train_x, args, device)
        torch.save(dec.state_dict(), dec_cache)

    decoder_metrics = D.evaluate_decoder(dec, test_codes, test_y, test_x, judge, "cnf-soft")
    order = torch.argsort(test_y)
    with torch.no_grad():
        recon = (D.decode(dec, test_codes[order], test_y[order]) > 0.5).float()
        g.save_grid(os.path.join(args.samples_dir, f"{args.tag}_recon.png"), recon[: CLASSES * 10], CLASSES, 10, args.size)

    gen = D.CodeGenerator(args.latent, args.noise, args.gen_hidden).to(device)
    disc = D.CodeDiscriminator(args.latent, args.gen_hidden).to(device)
    gen, best = D.train_gan(gen, disc, train_codes, train_y, dec, judge, args, device, args.samples_dir)
    gen_path = os.path.join(args.work_dir, f"gen_{args.tag}.pt")
    torch.save(dict(gen=gen.state_dict(), metrics=dict(judge=best)), gen_path)

    with torch.no_grad():
        labels_eval = torch.arange(CLASSES, device=device).repeat_interleave(args.eval_per_class)
        z = torch.randn(len(labels_eval), args.noise, device=device)
        codes = torch.bernoulli(torch.sigmoid(gen(z, labels_eval)))
        gan_metrics = D.eval_codes(dec, codes, labels_eval, judge, args.size, f"{args.tag}_gan_final", args.samples_dir, args.eval_per_class)
    print(f"  final GAN samples: {gan_metrics}", flush=True)

    metrics = dict(ae=ae_metrics, decoder=decoder_metrics, gan=gan_metrics)
    D.export_web(gen, dec, metrics, args, args.out_dir)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
