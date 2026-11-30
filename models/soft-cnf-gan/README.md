# Soft-CNF latent GAN (MNIST 28×28)

This directory holds the model for the **Soft-CNF GAN** tab. The app loads
these files lazily the first time the tab is opened:

- `model.json` — model config, parameter count, decoder recipe, and training
  metrics;
- `weights.bin` — float32 little-endian weights in the layout expected by
  `cnf_gan_create` (generator MLP followed by the CNF `sel` and `sign`
  fields).

The model is trained by `experiments/soft_cnf/cnf_gan_demo.py` on a Colab
T4 GPU and copied here from the export directory:

```sh
colab download -s cnfgan /content/cnf_gan_export/model.json \
  apps/only-gates-ai/public/models/soft-cnf-gan/model.json
colab download -s cnfgan /content/cnf_gan_export/weights.bin \
  apps/only-gates-ai/public/models/soft-cnf-gan/weights.bin
```

Architecture: a 32-noise → 128 → 128 → 32 MLP latent generator followed by a
field of 784 single-output soft CNFs (m=32, k=8, dense selection, product OR,
geomean AND). The soft formula value is the sampler; the binary view is a
0.5 threshold.
