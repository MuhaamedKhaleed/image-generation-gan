# Local DCGAN image generator

A 64x64 DCGAN that trains from scratch on a folder of images, plus a GPU script for Fashion-MNIST garments with a FID measurement. No pretrained weights and no datasets are committed.

![CI](https://github.com/MuhaamedKhaleed/image-generation-gan/actions/workflows/ci.yml/badge.svg?branch=main)

## Live demo

Try the trained generator in the browser, no install: https://fashion-dcgan-garment-demo.streamlit.app/

## Result

Latest run: a free Colab T4 (18,291 steps, ~39 epochs inside a 3.3-hour cap) on all 60,000 Fashion-MNIST garments, with an EMA (averaged) generator and keep-best checkpointing. Best FID 133.34 at epoch 20 (that checkpoint is the one saved); the final epoch 39 scored 153.36. Evidence grid and report: https://huggingface.co/muhamedkhaleed/fashion-dcgan

| Epoch | 1 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 34 | 36 | 38 | 39 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FID (EMA, lower is better) | 299.96 | 204.67 | 191.83 | 169.29 | 160.84 | 151.54 | 172.75 | 162.23 | 133.34 | 161.46 | 179.33 | 158.54 | 145.01 | 185.65 | 155.99 | 152.27 | 150.49 | 154.88 | 153.36 |

Earlier run: a free Kaggle T4 (30 epochs, 14,070 steps, about 2.6 hours), no EMA. Top block: real data. Below: generated samples after epoch 1, 10 and 30, with FID.

![Real vs generated](docs/1-gpu-v3-fid-evidence.png)

| Epoch | 1 | 5 | 10 | 15 | 20 | 25 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FID (lower is better) | 297 | 226 | 169 | 148 | 144 | 140 | 160 |

![FID per measured epoch, both runs](docs/figures/gan-fid-curves.png)

Real vs real scores 2.8, so the model is far from the data. FID improves until the instance noise finishes annealing, then degrades (140 to 160 in the old run, 133 to ~150+ in the new one); keep-best keeps the best measured model instead of the last one. One seed, one run. Garments, not faces, so FID is not comparable to photo benchmarks. Samples are visibly recognizable but some are blurry or malformed. Details and the two earlier collapsed runs (cause and fix) are in [docs/gpu-training.md](docs/gpu-training.md).

![Sixteen garments sampled from the saved generator in the live demo](docs/figures/demo-generated-samples.png)

Screenshot of the live app at seed 42: sixteen samples drawn from the keep-best checkpoint in the browser, with no local setup.

The app source is in [`demo/`](demo/) in this repository. Run it yourself:

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e .                         # this project, for the `local_gan` package
pip install -r demo/requirements.txt     # streamlit, torch, huggingface_hub
streamlit run demo/app.py
```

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
python scripts/gpu_train.py --data ./real-source --output ./gpu-out --device cuda --images 60000 --epochs 30 --batch-size 128 --fid-every 5 --ema --fid-start 6 --noise-anneal-fraction 0.6 --keep-best --max-hours 3.3
```

`--ema` evaluates and saves an exponentially averaged generator, `--keep-best` saves the best-FID checkpoint instead of the last one, `--fid-start` skips early FID passes, `--noise-anneal-fraction` sets the fraction of training over which instance noise falls to 0, and `--max-hours` stops cleanly at a time cap (0 = off).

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
