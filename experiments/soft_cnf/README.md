# Soft-CNF experiments

A single differentiable layer shaped like a CNF formula:

```
clause_c = 1 - prod_i (1 - g_{c,i} * literal_{c,i})
formula  = soft_AND(clause_1, ..., clause_m)
```

`g` selects `k` variables per clause (straight-through top-k), and a learned
sign per variable decides whether the literal is `x_i` or `1-x_i`.  Training
learns both the variable selection and the inversion pattern.

## Files

- `soft_cnf.py` -- model, data generators, training loop, local search,
  baselines, and CLI suites.
- `colab_runner.py` -- drives the larger sweeps on a Colab VM
  (`PART=main`, `PART=boolean`, `PART=ensemble`).
- `ensemble.py` -- standalone majority-vote experiment.
- `aggregate.py` -- turns JSONL results into a Markdown table.
- `REPORT.md` -- results and discussion.
- `cnf_generate.py` -- one single-output CNF per pixel, plus MLP controls, for
  direct VAE/AE/GAN digit generation.
- `cnf_latent.py` -- frozen-encoder latent experiment; trains a soft-CNF field
  decoder on a small binary code and saves a checkpoint.
- `cnf_prior.py` -- latent GAN and latent DDPM priors for that decoder.
- `GENERATION.md` -- the generation experiments and the recommended
  latent-decoder recipe.
- `generation_samples/` -- sample grids from the generation runs.

## Quick start

```bash
# local sanity check
python3 experiments/soft_cnf/soft_cnf.py --suite sanity

# planted 3-SAT sweep with the MLP baseline
python3 experiments/soft_cnf/soft_cnf.py --suite main --baselines

# Boolean-function expressivity (parity, random, majority, multiplexer)
python3 experiments/soft_cnf/soft_cnf.py --suite boolean

# vote over independent members
python3 experiments/soft_cnf/ensemble.py --n 6 --m 8 --model-m 16 --members 15

# generation: a CNF field decoder on a 32-bit latent, then a latent prior
python3 experiments/soft_cnf/cnf_latent.py --latent 32 --binary-codes \
  --cnf-m 32 --cnf-k 8 --selection dense --decoder-lr 0.01
python3 experiments/soft_cnf/cnf_prior.py \
  --checkpoint experiments/soft_cnf/samples/latent_decoder.pt --prior gan --epochs 200
```

## Colab

```bash
colab new -s soft-cnf
colab upload experiments/soft_cnf/soft_cnf.py /content/soft_cnf.py -s soft-cnf
colab exec -s soft-cnf -f experiments/soft_cnf/colab_runner.py \
  --env PART=main --timeout 5400
colab download /content/results.jsonl experiments/soft_cnf/results.jsonl -s soft-cnf
colab stop -s soft-cnf
```

Use `PART=boolean` or `PART=ensemble` for the other groups.  Results are
appended after every run, so a timeout leaves partial data.

## Headline result

The raw product AND (`prod_c clause_c`) has a gradient that vanishes
exponentially with the number of clauses.  Replacing it with a normalized
product (`geomean`), a soft min (`softmin`), or a multiply/add blend
(`product_mean`) changes parity from 0.80 to 1.00 balanced accuracy on
`n=6`.  The soft OR is not the bottleneck; keep it as a product.

See `REPORT.md` for the full tables and the recommended recipe.

### Generation follow-up

`GENERATION.md` answers the reverse question. A single CNF has one output, so a
P-pixel generator is a field of P single-output CNFs sharing a latent code. A
field trained from scratch as a GAN does not work, but the **soft** formula as a
**decoder** for a 32-bit binary latent does: it matches an MLP decoder on real
codes (soft IoU 0.666 vs 0.699) and, with a small latent GAN or DDPM prior,
generates recognizable digits (best latent-GAN epoch 95% judge; latent DDPM
87%). The hard Boolean circuit is not the generative object; the CNF belongs in
the latent decoder (or a discriminator), not in a 784-pixel denoiser.

## Compute

The `n=6-8` sweeps are faster on CPU (GPU launch overhead dominates): a T4
is 0.43x CPU speed at `n=6`.  The T4 becomes useful at `n>=10` (4.9x at
`n=10`, 50x at `n=12`).  Run `gpu_bench.py` on a T4 session to reproduce.
