# Local DCGAN image generator

A 64x64 DCGAN that trains from scratch on a folder of images, plus a GPU script for Fashion-MNIST garments. No pretrained weights and no datasets are committed.

![CI](https://github.com/MuhaamedKhaleed/image-generation-gan/actions/workflows/ci.yml/badge.svg?branch=gan-engineering-pilot)

## Result

A free Kaggle T4 run (10 epochs, 4,690 steps, about 52 minutes) produced recognizable garments: sandals, dresses, tops, trousers, jackets. The top block is real data, the bottom block is generated.

![Real vs generated](docs/5-gpu-v2-evidence.png)

Caveats: visual check only, no FID or diversity score, garments not faces, some samples are blurry. Two earlier runs collapsed (discriminator loss 0.0); the cause and the fix (label smoothing plus annealed instance noise) are in [docs/gpu-training.md](docs/gpu-training.md).

## Run it

Quick check on CPU with invented images (Python 3.11, Linux x86_64, [uv](https://docs.astral.sh/uv/)):

```sh
uv sync --locked --extra dev --extra ml
uv run python scripts/synthetic_demo.py
uv run dcgan train synthetic-demo/images synthetic-demo/trained --epochs 1 --batch-size 2 --latent 3 --width 2 --max-steps 1
uv run dcgan sample synthetic-demo/trained/checkpoint.pt synthetic-demo/samples --count 2
```

Real result on a free GPU (Kaggle or Colab):

```sh
python scripts/fetch_real_data.py --output ./real-source
python scripts/gpu_train.py --data ./real-source --output ./gpu-out --device cuda --images 60000 --epochs 10 --batch-size 128
```

This writes `evidence-grid.png` and `report.json` to `gpu-out`. Output folders must not already exist.

## Tests

```sh
uv run pytest --cov=local_gan --cov-report=term-missing
uv run ruff check src tests && uv run mypy src
```

Tests run on synthetic images and cover GAN updates, shapes, checkpoints, corrupt inputs and CLI errors. They measure engineering logic, not image quality.

## Limits

- DCGAN, not StyleGAN2. No face quality, privacy or generalization claim.
- Fashion-MNIST is MIT-licensed. CelebA rights block a committed face dataset; see the docs.
- Checkpoints hold weights only, so training cannot resume exactly. Load only trusted checkpoints.
- More: [verification](docs/verification.md), [CPU quality](docs/quality-cpu.md), [real data](docs/real-data.md).

Project-owned files are MIT (see LICENSE and LICENSE-SCOPE.md).
