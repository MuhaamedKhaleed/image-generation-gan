# Local DCGAN image generator

A 64x64 DCGAN that trains from scratch on a folder of images, plus a GPU script for Fashion-MNIST garments with a FID measurement. No pretrained weights and no datasets are committed.

![CI](https://github.com/MuhaamedKhaleed/image-generation-gan/actions/workflows/ci.yml/badge.svg?branch=gan-engineering-pilot)

## Result

A free Kaggle T4 run (30 epochs, 14,070 steps, about 2.6 hours) on all 60,000 Fashion-MNIST garments. Top block: real data. Below: generated samples after epoch 1, 10 and 30, with FID.

![Real vs generated](docs/1-gpu-v3-fid-evidence.png)

| Epoch | 1 | 5 | 10 | 15 | 20 | 25 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FID (lower is better) | 297 | 226 | 169 | 148 | 144 | 140 | 160 |

Real vs real scores 2.8, so the model is far from the data. FID improved until epoch 25, then got worse at epoch 30: the final model is not the best one measured, and the gain from 10 to 30 epochs is small. One seed, one run. Garments, not faces, so FID is not comparable to photo benchmarks. Samples are visibly recognizable but some are blurry or malformed. Details and the two earlier collapsed runs (cause and fix) are in [docs/gpu-training.md](docs/gpu-training.md).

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
pip install pytorch-fid
python scripts/fetch_real_data.py --output ./real-source
python scripts/gpu_train.py --data ./real-source --output ./gpu-out --device cuda --images 60000 --epochs 30 --batch-size 128 --fid-every 5
```

This writes `evidence-grid.png`, `progress/` sample grids and `report.json` (with FID per epoch) to `gpu-out`. Output folders must not already exist. FID downloads the pytorch-fid Inception weights on first use.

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
