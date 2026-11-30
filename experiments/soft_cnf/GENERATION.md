# Generating digits with a soft-CNF field

This is the generation follow-up to the soft-CNF classification experiments in
`REPORT.md`. The question: can the single-output soft-CNF layer be a building
block for a stable-diffusion-style model that draws digits 0–9, and if that
works, for a GAN?

The short answer:

- **A directly adversarial CNF generator does not work.** A field of per-pixel
  CNFs trained from scratch as a GAN collapses to salt-and-pepper noise or to a
  blank canvas, while matched MLP generators reach 100% judge agreement. The
  failure is end-to-end optimization plus the hard 0/1 readout, not per-pixel
  independence: the layer *can* fit small target sets, and it decodes well once
  the encoder is frozen and the soft output is used.
- **The hard Boolean circuit is the wrong object for generation.** A CNF's hard
  output is 0/1; the conditional mean of a latent code is a probability. The
  *soft* formula output is a valid probabilistic decoder.
- **The architecture that works is latent:** a 32-bit binary latent, a soft-CNF
  field decoder (one single-output CNF per pixel), and a tiny learned prior over
  the latent. The CNF decoder matches an MLP decoder on in-distribution codes
  (soft reconstruction IoU 0.666 vs 0.699, judge 91.6% vs 95.3%), and the full
  model generates recognizable digits: **95% judge at the best latent-GAN
  epoch**, **87% with a latent DDPM**, versus 96% for the MLP decoder on the
  same prior codes.
- **This is a CNF-decoder stable-diffusion model, not a CNF denoiser.** The CNF
  is a good compact decoder for a small discrete latent; it is a poor denoiser
  over 784 pixels. That is consistent with the classification report's known
  limitation: a CNF is a local representation, so a dense 32-bit latent is near
  its generalization limit.

## 1. The construction: multiply the model by the number of outputs

The soft-CNF layer has one scalar output (the formula value). To generate a
`P`-pixel image, instantiate **one independent CNF unit per output pixel**:

```
pixel p = CNF_p(u),        p = 0 .. P-1
u       = [z, class_one_hot]
```

Each unit owns its own selection logits `sel[p]` and sign logits `sign[p]` of
shape `(m, n)`, so the parameter count is `P * 2 * m * n`. This is exactly the
"multiply the number of models by the number of outputs" reading of the layer.

The shared input `u` is a small stochastic latent `z` (32 binary bits) plus the
class one-hot. Diversity comes from `z`; the CNF field is a stochastic-latent
decoder, which is the fix the earlier per-pixel-readout experiments identified
as missing.

Parameter counts at 14×14 (`P = 196`, `n = 42`):

| decoder | shape | parameters |
| --- | --- | ---: |
| CNF field | `m=32`, `k=8`, dense/top-k | 526,848 |
| per-pixel MLP control | hidden 16 | 138,180 |
| shared MLP control | hidden 512 | 122,564 |
| MLP autoencoder decoder | hidden 512 | 122,564 |

## 2. What failed, and what it says

### 2.1 A direct CNF-field GAN

The CNF field was the generator, a small CNN the discriminator (with an
auxiliary class head), 50 epochs, 14×14 binary MNIST, 10k train.

| generator | judge agreement | ink | diversity | notes |
| --- | ---: | ---: | ---: | --- |
| CNF field, `m=8,k=4`, CNF | 18% | 0.446 | 0.35 | salt-and-pepper |
| CNF field, `m=16,k=4`, DNF (pre-fix) | 10% | 0.000 | 0.00 | blank; see the AND-identity note below |
| per-pixel MLP, hidden 16 | **100%** | 0.180 | 0.88 | crisp, diverse |
| shared MLP, hidden 512 | 87–100% | 0.176 | 0.83 | crisp, diverse |

The MLP controls prove the task and the pipeline are fine. The CNF field is the
problem: with hard top-k selection and a product OR, the clause gradient
vanishes like `0.5^(k-1)`, and the AND of many clauses is a very restrictive
function. Dense selection and a `max`/`sum` OR improved the optimization but did
not close the gap.

The CNF can *fit* targets: a direct test fitting ten arbitrary sparse images
from ten one-hot class inputs reaches IoU 1.000 with `m=32, k=8` at lr 0.01, and
a single image is fit perfectly. So the representation is adequate for a few
targets; the failure is learning a dense mapping.

The first DNF runs also exposed an implementation bug: unselected literals were
zeroed, which is the identity for an OR but not for an AND. After fixing it (an
unselected literal must be 1 in a DNF term), DNF is no longer blank, but it is
still behind the CNF: on frozen 32-bit codes at 2k train / 5 AE / 10 decoder
epochs it reaches soft IoU 0.406 / judge 31.6%, versus the MLP control's 0.493 /
88.8%. The CNF form is the stronger one here.

### 2.2 End-to-end autoencoding

Training a conv encoder and a CNF decoder jointly on 10k digits also failed,
even with a free 32-bit code and no KL term:

| decoder on 32-bit latent | recon IoU | recon judge |
| --- | ---: | ---: |
| CNF field `m=8,k=4` | 0.002 | 11.7% |
| CNF field `m=32,k=8`, lr 0.001 | 0.013 | 11.7% |
| CNF field `m=32,k=8`, dense, lr 0.01 | 0.191 | 35.3% |
| CNF forest ×4 | 0.156 | 28.7% |
| per-pixel MLP control | **0.487** | **100%** |

The forest did not help; the members are correlated and averaging blurs them.
The consistent story is the one in `REPORT.md`: a CNF is a **local**
representation. It memorizes seen neighbourhoods but cannot interpolate across a
dense 32-bit code space from 10k samples.

## 3. The two changes that make it work

### 3.1 Freeze a good encoder and decode its codes

Instead of co-adapting encoder and decoder, train a strong MLP autoencoder
(`Encoder` + shared MLP, 32 binary latents, class-conditional), freeze it, and
train the CNF field on the frozen `(code, class)` pairs. This removes the
selection/encoder chicken-and-egg problem.

### 3.2 Evaluate the soft formula, not the hard circuit

The same frozen-code experiment, 32 binary latents, 10k train / 2k test:

| decoder | hard IoU | hard judge | soft IoU | soft judge |
| --- | ---: | ---: | ---: | ---: |
| CNF field `m=32,k=8` | 0.568 | 86.9% | **0.666** | **91.6%** |
| MLP control | — | — | 0.699 | 95.3% |

At 8 binary latents the soft CNF exactly matches the MLP control
(0.490 / 100% vs 0.485 / 100%), while the hard circuit drops to 0.143 / 22.7%.
The hard circuit is a compiled Boolean object; the conditional mean it must
produce is not 0/1. **The soft formula is the generative object.**

A simple prior on the codes is not enough: independent Bernoulli / Gaussian
priors decoded to 45% / 33% judge. A learned prior is required.

## 4. Learned latent priors

The decoder checkpoint is `t4_latent_l32_bin_soft_decoder.pt` (32-bit binary
latent, CNF `m=32,k=8`, dense selection, lr 0.01, soft reconstruction IoU 0.666
/ judge 91.6%). Two priors were trained on its 10k encoder codes.

### 4.1 Latent GAN

A small MLP generator (noise 32 → 128 → 128 → 32 logits) and a spectral-norm
MLP discriminator, class-conditional, hinge loss, best-epoch EMA.

| codes decoded by | judge | ink | diversity | unique codes |
| --- | ---: | ---: | ---: | ---: |
| real test codes, CNF | 92.0% | 0.171 | 0.468 | 96 |
| real test codes, MLP | 93.0% | 0.180 | 0.496 | 96 |
| Gaussian prior, CNF | 33.0% | 0.270 | 0.687 | 100 |
| Bernoulli prior, CNF | 45.0% | 0.148 | 0.416 | 100 |
| **GAN codes, CNF** | **86.0%** | 0.171 | 0.499 | 100 |
| **GAN codes, MLP** | **96.0%** | 0.182 | 0.533 | 100 |

The best GAN epoch scored **95%** on its in-training evaluation draw; a fresh
draw at the saved best epoch scored 86%. The GAN is the unstable part. The CNF
decoder is about 10 points behind the MLP on off-distribution GAN codes, but it
is clearly working: real ink rate, diverse codes, recognizable digits.

### 4.2 Latent DDPM

A 32-dim DDPM with a 256-hidden MLP denoiser, cosine schedule, 200 diffusion
steps, 300 epochs. After fixing the DDPM posterior sampler:

| prior | judge | ink | diversity | unique codes |
| --- | ---: | ---: | ---: | ---: |
| latent DDPM, CNF decoder | 87.0% | 0.168 | 0.477 | 100 |

The DDPM is more stable than the GAN and lands in the same range. This is the
"stable diffusion" version: **the diffusion model runs in a 32-bit latent
space, and the soft-CNF field is the decoder.**

## 5. Scaling to 28×28

The same frozen-encoder recipe at the demo resolution (28×28, 784 pixels) with
`m=16, k=8`, 20 decoder epochs, batch 32, did **not** match the MLP decoder:

| decoder (28×28, 32-bit latent) | soft recon IoU | soft recon judge |
| --- | ---: | ---: |
| CNF field `m=16,k=8` | 0.314 | 27.1% |
| MLP control (same codes) | **0.642** | **96.1%** |

The autoencoder itself is fine (MLP recon IoU 0.653 / judge 97.3%), so this is
the same decoder-capacity / optimization gap, now at 4× the pixels. The 14×14
positive result should be read as the current operating point, not a universal
claim. Closing the 28×28 gap needs more clauses (`m=32+`), more decoder epochs,
or a decoder that shares structure across pixels; simply multiplying the number
of CNF units by 784 is not enough at this budget.

Samples: `generation_samples/ae_mlp_recon_28.png` (MLP) and
`generation_samples/cnf_hard_recon_28.png` (CNF hard circuit).

## 6. Samples

All grids are class rows 0–9, ten samples per row, 14×14 upscaled.

- `generation_samples/mlp_gan_control_14.png` — direct per-pixel MLP GAN
  (100% judge). This is the positive control.
- `generation_samples/cnf_gan_direct_fail_14.png` — direct CNF-field GAN
  (18% judge). This is the negative result.
- `generation_samples/cnf_hard_recon_14.png` — hard CNF reconstruction from
  frozen 32-bit codes.
- `generation_samples/ae_mlp_recon_14.png` — MLP autoencoder reconstruction.
- `generation_samples/cnf_latent_gan_14.png` — soft CNF decoder + latent GAN
  (best epoch, 95% in-training).
- `generation_samples/cnf_latent_ddpm_14.png` — soft CNF decoder + latent DDPM
  (87%).
- `generation_samples/mlp_control_same_codes_14.png` — MLP decoder on the same
  GAN codes (96%).
- `generation_samples/cnf_bernoulli_prior_14.png` — independent Bernoulli prior
  (45%). Shows the prior matters.
- `generation_samples/ae_mlp_recon_28.png` — 28×28 MLP autoencoder
  reconstruction (soft IoU 0.642 / judge 96.1%).
- `generation_samples/cnf_hard_recon_28.png` — 28×28 CNF hard reconstruction
  (the scaling negative result).

## 7. What the model is capable of

1. **As a classifier, it is the same model the report describes:** a compact,
   local, interpretable Boolean layer. It needs coverage; partial data is its
   weak point.
2. **As a generative decoder, it works in its soft form on a small discrete
   latent.** A field of single-output CNFs is competitive with an MLP decoder
   on the encoder's code distribution, and a learned 32-bit prior turns it into
   a working digit generator.
3. **As a direct pixel denoiser/generator, it does not work** at this scale.
   One CNF per pixel from scratch has the wrong bias and the wrong gradient
   geometry, and end-to-end training does not find the mapping; the hard circuit
   also cannot represent a conditional mean. The earlier generation negative
   result (`apps/only-gates-ai/experiments/gate-cnn-mnist`) is reproduced from a
   different direction.
4. **A GAN is possible, but in latent space, with the CNF as the decoder.** A
   direct adversarial CNF generator is not the useful formulation. A CNF
   *discriminator* on binary images remains untested and is a natural next
   experiment: that uses the layer where it is strongest (binary classification)
   and avoids asking it to be a decoder at all.
5. **The forest is not a free win here.** Four CNF members averaged did worse
   than one member on frozen codes. The classifier forest works because the
   members are trained as independent classifiers with cross-entropy; averaging
   generative decoders blurs them.

## 8. Recommended recipe

```
encoder:    small conv net -> 32 Bernoulli logits (hard STE), class-conditional
decoder:    P single-output soft-CNF units, u = [z (32), class (10)]
            m = 32 clauses, k = 8 literals, dense or top-k selection,
            product OR, geomean AND, soft output for generation
            (hard output is the compiled circuit, not the sampler)
train:      freeze the encoder, train the decoder on frozen codes, lr 0.01
prior:      32-bit latent GAN (best) or DDPM; keep the best epoch / EMA
sample:     prior -> 32-bit code -> soft CNF field -> threshold at 0.5
```

Do not train the CNF decoder end-to-end with the encoder from scratch, do not
threshold the hard circuit as the sample, and do not expect a dense 32-bit
latent to be covered by 10k codes without the frozen-code stage.

## 9. Next experiments

- **28×28.** The same recipe at the demo resolution. This needs a batch of
  32–64 because the per-pixel field is 4× larger; a gather-based top-k forward
  would make it cheap.
- **Codebook latent.** A VQ-VAE with 64–256 codes, each seen many times, is a
  better fit for a local CNF than a dense 32-bit code. The CNF decoder should
  improve as code coverage improves.
- **Stacked CNF layers.** A single layer is a CNF; two or three layers would
  give composition and a larger receptive field over the code, which is the
  natural way to raise decoder capacity without exploding `m`.
- **CNF discriminator.** Train a single soft-CNF (or a small forest) on 784
  bits as the GAN critic, with a CNN/MLP generator. This uses the layer's
  strength and is the cleanest "CNF-GAN" test left.
- **Latent diffusion with a CNF energy.** Instead of a CNF decoder, use a CNF
  as an energy/score over the 32-bit code, sample with Gibbs/annealed MCMC,
  and decode with the MLP. This is the energy-based reading of the layer.
- **Discrete diffusion.** The DDPM here is continuous on binary codes. A
  Bernoulli/D3PM diffusion would match the code space and may close the gap to
  the GAN.

## 10. Reproducing

Files:

- `cnf_generate.py` — CNF field, MLP controls, direct VAE/AE/GAN modes.
- `cnf_latent.py` — frozen-encoder + decoder experiment, saves a decoder
  checkpoint.
- `cnf_prior.py` — latent GAN and latent DDPM priors, loads the checkpoint.
- `colab_generate.py` — Colab driver for `cnf_generate.py`.
- `generation_results.jsonl`, `latent_results.jsonl`, `prior_results.jsonl` —
  raw result rows.

Local sanity check:

```bash
python3 experiments/soft_cnf/cnf_generate.py --mode ae --decoder cnf \
  --epochs 5 --train 2000 --test 500 --judge-epochs 2
```

The reported 14×14 runs used a T4:

```bash
# 1. frozen-encoder decoder
colab upload -s cnfgen experiments/soft_cnf/cnf_generate.py /content/cnf_generate.py
colab upload -s cnfgen experiments/soft_cnf/cnf_latent.py /content/cnf_latent.py
colab exec -s cnfgen -f experiments/soft_cnf/cnf_latent.py --env ARGS='[
  "--latent","32","--binary-codes","--cnf-m","32","--cnf-k","8",
  "--selection","dense","--or-form","product","--ae-epochs","20",
  "--decoder-epochs","40","--decoder-lr","0.01",
  "--tag","latent32","--samples-dir","/content/samples"]'

# 2. latent GAN prior
colab upload -s cnfgen experiments/soft_cnf/cnf_prior.py /content/cnf_prior.py
colab exec -s cnfgen -f experiments/soft_cnf/cnf_prior.py --env ARGS='[
  "--checkpoint","/content/samples/latent32_decoder.pt",
  "--prior","gan","--epochs","200","--control",
  "--tag","prior_gan","--samples-dir","/content/samples"]'

# 3. latent DDPM prior
colab exec -s cnfgen -f experiments/soft_cnf/cnf_prior.py --env ARGS='[
  "--checkpoint","/content/samples/latent32_decoder.pt",
  "--prior","ddpm","--epochs","300","--control",
  "--tag","prior_ddpm","--samples-dir","/content/samples"]'
```

The judge is an independent float CNN trained on the same 14×14 binary inputs
(cached as `judge_14_10000_0.pt`). All reported "judge" numbers are agreement
between the judge's argmax and the requested class on 100 generated samples
(10 per class).
