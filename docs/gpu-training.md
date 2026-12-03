# Larger GPU training (Kaggle/Colab)

The 24-step CPU wiring demo proves the loop runs; it does not produce
recognizable garments. `scripts/gpu_train.py` trains the same package DCGAN
topology (`local_gan.model.networks`) on the full official Fashion-MNIST
training set with an explicit `--device`, so a free Kaggle or Colab GPU works.
Fashion-MNIST is MIT-licensed (Zalando SE 2017); it is garments, not faces.

## Run on a fresh clone (free Kaggle/Colab GPU)

```sh
python scripts/fetch_real_data.py --output ./real-source
python scripts/gpu_train.py --data ./real-source --output ./gpu-out --device cuda --images 60000 --epochs 10 --batch-size 128
```

Use `--device cpu` locally; the CPU path was verified on a tiny run. The script
saves a format-1 checkpoint that `dcgan sample` loads unchanged, plus
`report.json` and `evidence-grid.png` (real inputs vs generated samples).
On Kaggle/Colab, install nothing pinned to CPU: clone the branch, put `src` on
`PYTHONPATH` (the locked environment targets Linux x86_64 CPU torch), and use
the runtime's preinstalled CUDA torch.

## Actual recorded result

Kaggle GPU run `gan-kaggle-run` (private notebook in the owner's Kaggle
account, GPU T4 x2, torch 2.11.0+cu130, CUDA verified available):

| attempt | learning rate | outcome |
| --- | --- | --- |
| 2026-11-25 13:47 EET | 0.0004 (repo default) | Discriminator collapse: discriminator loss reached 0.0 by step 100 and stayed there, generator loss flat near 51 with no useful gradient. Run stopped; no checkpoint kept. |
| 2026-11-25 14:21 EET | 0.0002 (canonical DCGAN rate, now the script default) | Same collapse at the lower rate: 1,407 steps (3 epochs, 60,000 images, batch 128) in 864.5s on a Tesla T4 (CUDA verified, seed 42). Discriminator loss 0.0 by step 100, generator loss flat near 51-61; the evidence grid is pure noise, no garment structure. The session printed a checkpoint sha256 (ba0a706ea0bb731a8b84de37e5f54a6a69624a8ebdcad70442d1d205bed0e173) and read the checkpoint back; the notebook's saved version kept no output files, so no durable saved checkpoint is verified. No third tuning attempt without coordination. |

Both Nov 25 attempts collapsed. Cause (diagnosed from the logs): the
discriminator separated real from fake using a trivial cue, because grayscale
garments converted to RGB have exactly equal R, G and B channels. The v2 run
below fixes this with one-sided label smoothing and annealed instance noise. `report.json` carries a neutral `run_status` field (a
run record, not a quality assertion); judge `evidence-grid.png` directly.

## v2 run: anti-collapse fix (works)

`scripts/gpu_train.py` now has `--label-smooth` (default 0.9, real labels
only) and `--instance-noise` (default 0.2, decays linearly to 0), and logs
D(real) and D(fake) means.

Kaggle GPU run `gan-v2-anticollapse-run` (private notebook, Tesla T4,
torch 2.11.0+cu130, seed 42): 10 epochs, 4,690 steps, 3,138s, full 60,000
images. Discriminator loss stayed in a live range (about 0.4 to 1.2) for the
whole run instead of dropping to 0.0. Last logged rows: step 4400 g_loss
5.61, d_loss 0.85, D(real) 0.89, D(fake) 0.33; step 4600 d_loss 0.40,
D(fake) 0.05.

![v2 evidence grid](5-gpu-v2-evidence.png)

Top: real Fashion-MNIST inputs. Bottom: DCGAN samples after training. Many
samples are recognizable (sandals, dresses, tops, trousers, jackets); some are
blurry or malformed. This is a visual check only: no FID, no diversity or
memorization measure, 64x64 grayscale-as-RGB garments. The checkpoint was
deleted inside the run before output save (sha256
7427d91a22ab73546b73eed49c0d8f3bf0d0404f2667c61f903d5b4e8e93c714 recorded
for the record); no weights are stored anywhere. To get a checkpoint, rerun
the command above (about 1 hour on a free T4).

## Face generation options (research, not adopted)

The original notebook targeted faces; its weights were not recovered. Checked
options and why none is bundled:

- CelebA dataset: non-commercial research use only, requires agreement;
  redistribution restricted. Suitable for a personal research rerun, not for a
  committed artifact.
- `huggan/dcgan-celeba-faces` pretrained weights: no license field on the
  model card (checked via the Hugging Face API), so not adopted.
- Other public CelebA DCGAN uploads are personal repositories with unverified
  training-data provenance.

Do not use generated faces to impersonate real people.
