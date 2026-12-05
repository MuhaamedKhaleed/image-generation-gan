"""Explicit GPU/CPU Fashion-MNIST training at a real scale. Never runs on import.

Uses the package network topology from local_gan.model with an explicit device
so free Kaggle/Colab GPUs work. Saves the same format-1 checkpoint that
`dcgan sample` loads, plus a report and an evidence grid. This is a larger
engineering run, not a face-quality or diversity claim. With --fid-every it
also measures FID (Frechet Inception Distance, lower is better) against real
training garments using the pytorch-fid Inception weights, and writes small
sample grids per measurement. Weights of the trained generator are never kept
by the notebook workflow; only the numbers and images are.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Folder from fetch_real_data.py")
    parser.add_argument("--output", required=True, help="New output folder")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:0")
    parser.add_argument(
        "--images", type=int, default=60000, help="Leading training images used"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent", type=int, default=100)
    parser.add_argument("--width", type=int, default=128)
    # Canonical DCGAN rate. The repository default 0.0004 was observed to
    # collapse at this scale: discriminator loss reached 0.0 by step 100 and
    # the generator received no useful gradient (Kaggle T4 run, 2026-11-25).
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    # Anti-collapse techniques, both from the published GAN literature and
    # applied only to the training loop (the saved topology is unchanged):
    # one-sided label smoothing (Salimans et al. 2016) keeps the discriminator
    # from saturating; annealed instance noise (Sonderby et al. 2017) closes
    # trivial separators between the real and generated distributions early in
    # training. Fashion-MNIST garments converted to RGB have exactly equal
    # channels, a feature the discriminator exploited to reach 0.0 loss by
    # step 100 in both recorded Kaggle runs (2026-11-25).
    parser.add_argument(
        "--label-smooth",
        type=float,
        default=0.9,
        help="Real-image target; 1.0 disables one-sided label smoothing",
    )
    parser.add_argument(
        "--instance-noise",
        type=float,
        default=0.2,
        help="Initial Gaussian sigma added to real and fake inputs, annealed "
        "linearly to 0 over the run; 0 disables",
    )
    parser.add_argument(
        "--fid-every",
        type=int,
        default=0,
        help="Measure FID every N epochs (and after epoch 1); 0 disables. "
        "Needs `pip install pytorch-fid`.",
    )
    parser.add_argument(
        "--fid-samples",
        type=int,
        default=10000,
        help="Generated and real images per FID measurement",
    )
    parser.add_argument(
        "--ema",
        type=float,
        default=0.0,
        help="Generator EMA decay (e.g. 0.999). FID, samples and the saved "
        "checkpoint use the averaged generator; 0 disables",
    )
    parser.add_argument(
        "--noise-anneal-fraction",
        type=float,
        default=1.0,
        help="Fraction of steps over which instance noise falls to 0 "
        "(1.0 = whole run, the earlier behaviour)",
    )
    parser.add_argument(
        "--fid-start",
        type=int,
        default=1,
        help="Skip FID before this epoch (epoch 1 is always measured)",
    )
    parser.add_argument(
        "--keep-best",
        action="store_true",
        help="Save the checkpoint with the lowest measured FID, not the last",
    )
    parser.add_argument(
        "--max-hours", type=float, default=0.0, help="Stop after N hours; 0 = off"
    )
    args = parser.parse_args()
    import copy
    import gzip
    import hashlib
    import json
    import struct
    import time
    from pathlib import Path

    root = Path(args.data)
    out = Path(args.output)
    if out.exists():
        parser.error("Output exists; use a new directory.")
    if not 1 <= args.images <= 60000:
        parser.error("--images must be within 1..60000 (official train count).")
    if not 0.5 <= args.label_smooth <= 1.0:
        parser.error("--label-smooth must be within 0.5..1.0.")
    if not 0.0 <= args.instance_noise <= 1.0:
        parser.error("--instance-noise must be within 0.0..1.0.")
    if args.fid_every and not 2 * args.fid_samples <= args.images:
        parser.error("--fid-samples needs 2x that many --images (real vs floor).")

    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from torch import nn
    from torch.optim.adam import Adam

    from local_gan.model import generate, networks, sample

    raw = (root / "train-images.gz").read_bytes()
    if hashlib.md5(raw).hexdigest() != "8d4fb7e6c68d591d4c3dfef9ec88bf0d":
        parser.error(
            "train-images.gz MD5 mismatch; run scripts/fetch_real_data.py first."
        )
    b = gzip.decompress(raw)
    magic, count, rows, cols = struct.unpack(">IIII", b[:16])
    assert (magic, count, rows, cols) == (2051, 60000, 28, 28)
    images = np.frombuffer(b[16:], dtype=np.uint8).reshape(count, rows, cols)[
        : args.images
    ]
    # Match core.image_array preprocessing: RGB, bilinear 64x64, [-1, 1].
    resized = np.stack(
        [
            np.asarray(
                Image.fromarray(a).convert("RGB").resize((64, 64), Image.BILINEAR),
                dtype=np.float32,
            )
            for a in images
        ]
    )
    data = torch.from_numpy(resized.transpose(0, 3, 1, 2) / 127.5 - 1.0)
    data = data.contiguous()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available.")
    torch.manual_seed(args.seed)
    g, d = networks(args.latent, args.width)
    g.to(device)
    d.to(device)
    if args.ema:
        g_ema = copy.deepcopy(g)
        g_ema.eval()
    torch.backends.cudnn.benchmark = True
    data = data.to(device)
    g_ema = None
    best = {"fid": None, "state": None, "epoch": None}
    og = Adam(g.parameters(), lr=args.learning_rate, betas=(0.5, 0.999))
    od = Adam(d.parameters(), lr=args.learning_rate, betas=(0.5, 0.999))
    loss = nn.BCELoss()
    steps = 0
    total_steps = min(
        args.max_steps, args.epochs * max(1, len(data) // args.batch_size)
    )
    start = time.time()
    history = []
    fid_history = []
    fid_floor = None
    if args.fid_every:
        out.mkdir(parents=True)
        (out / "progress").mkdir()
        from pytorch_fid.fid_score import calculate_frechet_distance
        from pytorch_fid.inception import InceptionV3

        inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device)
        inception.eval()

        def stats(batch_fn, count):
            feats = []
            for i in range(0, count, 250):
                x = batch_fn(i, min(250, count - i)).to(device)
                with torch.no_grad():
                    feats.append(inception(x)[0].squeeze(-1).squeeze(-1).cpu())
            f = torch.cat(feats).numpy().astype("float64")
            return f.mean(0), np.cov(f, rowvar=False)

        def real_batch(offset):
            return lambda i, n: (data[offset + i : offset + i + n] + 1) / 2

        real_stats = stats(real_batch(0), args.fid_samples)
        other_stats = stats(real_batch(args.fid_samples), args.fid_samples)
        fid_floor = float(calculate_frechet_distance(*real_stats, *other_stats))
        print({"fid_floor_real_vs_real": round(fid_floor, 2)}, flush=True)
        fixed = torch.randn(
            16, args.latent, 1, 1, generator=torch.Generator().manual_seed(7)
        )

        def measure(epoch_number):
            gen = torch.Generator().manual_seed(1234)

            def fake_batch(i, n):
                z = torch.randn(n, args.latent, 1, 1, generator=gen).to(device)
                return (generate(g_ema or g, z) + 1) / 2

            fake_stats = stats(fake_batch, args.fid_samples)
            value = float(calculate_frechet_distance(*fake_stats, *real_stats))
            fid_history.append(
                {"epoch": epoch_number, "step": steps, "fid": round(value, 2)}
            )
            print(fid_history[-1], flush=True)
            if best["fid"] is None or value < best["fid"]:
                best["fid"], best["epoch"] = value, epoch_number
                best["state"] = {
                    k: v.detach().cpu().clone()
                    for k, v in (g_ema or g).state_dict().items()
                }
            grid = generate(g_ema or g, fixed.to(device))
            grid = ((grid.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255)
            sheet = Image.new("RGB", (8 * 66, 2 * 66), "white")
            for k in range(16):
                tile = Image.fromarray(grid[k].astype("uint8")).resize((64, 64))
                sheet.paste(tile, ((k % 8) * 66, (k // 8) * 66))
            sheet.save(out / "progress" / f"epoch-{epoch_number:02d}.png")

    for _epoch in range(args.epochs):
        order = torch.randperm(len(data), device=device).tolist()
        for i in range(0, len(data), args.batch_size):
            idx = order[i : i + args.batch_size]
            if len(idx) < 2:
                continue
            real = data[idx].to(device)
            noise = torch.randn(len(idx), args.latent, 1, 1, device=device)
            fake = g(noise)
            sigma = args.instance_noise * max(
                0.0,
                1.0 - steps / max(1.0, args.noise_anneal_fraction * total_steps),
            )
            real_in = real + sigma * torch.randn_like(real)
            fake_in = fake + sigma * torch.randn_like(fake)
            od.zero_grad(set_to_none=True)
            dr = d(real_in)
            df = d(fake_in.detach())
            dl = loss(
                dr, torch.full((len(idx),), args.label_smooth, device=device)
            ) + loss(df, torch.zeros(len(idx), device=device))
            dl.backward()
            od.step()
            og.zero_grad(set_to_none=True)
            gl = loss(d(fake_in), torch.ones(len(idx), device=device))
            if not bool(torch.isfinite(gl)) or not bool(torch.isfinite(dl)):
                raise SystemExit("Nonfinite training loss; no checkpoint saved.")
            gl.backward()
            og.step()
            steps += 1
            if g_ema is not None:
                with torch.no_grad():
                    for pe, pg in zip(
                        g_ema.state_dict().values(),
                        g.state_dict().values(),
                        strict=True,
                    ):
                        if pe.dtype.is_floating_point:
                            pe.mul_(args.ema).add_(pg, alpha=1 - args.ema)
                        else:
                            pe.copy_(pg)
            if steps % 100 == 0 or steps == 1:
                row = {
                    "step": steps,
                    "generator_loss": round(float(gl.detach().cpu()), 4),
                    "discriminator_loss": round(float(dl.detach().cpu()), 4),
                    "d_real_mean": round(float(dr.detach().mean().cpu()), 4),
                    "d_fake_mean": round(float(df.detach().mean().cpu()), 4),
                    "instance_noise_sigma": round(sigma, 4),
                }
                history.append(row)
                print(row, flush=True)
            if steps >= args.max_steps:
                break
        if args.fid_every and (
            _epoch == 0
            or ((_epoch + 1) % args.fid_every == 0 and _epoch + 1 >= args.fid_start)
            or _epoch + 1 == args.epochs
            or steps >= args.max_steps
        ):
            measure(_epoch + 1)
        if steps >= args.max_steps:
            break
        if args.max_hours and time.time() - start > args.max_hours * 3600:
            print({"stopped_early_after_epoch": _epoch + 1}, flush=True)
            if args.fid_every and (
                not fid_history or fid_history[-1]["epoch"] != _epoch + 1
            ):
                measure(_epoch + 1)
            break

    out.mkdir(parents=True, exist_ok=True)
    if args.keep_best and best["state"] is not None:
        (g_ema or g).load_state_dict(best["state"])
    if g_ema is not None:
        g = g_ema
    g.cpu()
    d.cpu()
    torch.save(
        {
            "format": 1,
            "latent": args.latent,
            "width": args.width,
            "generator": g.state_dict(),
            "discriminator": d.state_dict(),
            "seed": args.seed,
            "steps": steps,
        },
        out / "checkpoint.pt",
    )
    paths = sample(out / "checkpoint.pt", out / "samples", 16, args.seed)
    report = {
        "real_data": True,
        "dataset": "Fashion-MNIST",
        "subset": (
            f"first {len(data)} official training garments resized 64x64 RGB; not faces"
        ),
        "license": "MIT, Zalando SE 2017",
        "source": "https://github.com/zalandoresearch/fashion-mnist",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "device": str(device),
        "settings": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "latent": args.latent,
            "width": args.width,
            "learning_rate": args.learning_rate,
            "label_smooth": args.label_smooth,
            "instance_noise": args.instance_noise,
            "seed": args.seed,
            "ema": args.ema,
            "noise_anneal_fraction": args.noise_anneal_fraction,
            "keep_best": args.keep_best,
        },
        "best_fid_epoch": best["epoch"],
        "steps": steps,
        "elapsed_seconds": round(time.time() - start, 2),
        "history": history,
        "fid": {
            "samples_per_measurement": args.fid_samples,
            "floor_real_vs_real": None if fid_floor is None else round(fid_floor, 2),
            "by_epoch": fid_history,
            "note": "pytorch-fid Inception pool3 features, 64x64 images upsampled "
            "to 299, 10k generated vs 10k real training garments. Grayscale "
            "garments, so values are not comparable to FID on photos.",
        },
        "samples": len(paths),
        "checkpoint_sha256": hashlib.sha256(
            (out / "checkpoint.pt").read_bytes()
        ).hexdigest(),
        "run_status": (
            "Run record only, not a quality assertion. Inspect evidence-grid.png "
            "to judge the samples; FID (if present above) is the only number, "
            "and no diversity or memorization score is measured."
        ),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    canvas = Image.new("RGB", (8 * 84, 4 * 84 + 60), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), "Real Fashion-MNIST training inputs (garments)", fill="black")
    for i in range(16):
        tile = Image.fromarray(images[i]).convert("RGB").resize((80, 80))
        canvas.paste(tile, ((i % 8) * 84, 24 + (i // 8) * 84))
    draw.text((8, 24 + 2 * 84 + 4), "DCGAN samples after training", fill="black")
    for i, p in enumerate(paths):
        canvas.paste(
            Image.open(p).resize((80, 80)),
            ((i % 8) * 84, 24 + 2 * 84 + 24 + (i // 8) * 84),
        )
    canvas.save(str(out / "evidence-grid.png"))
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
