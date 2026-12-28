"""Matched local texture readers. Training needs labels. Prediction does not."""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import __version__
from .surface import MODES, features
from .volume import digest, fresh, image, read_json, reduce, write_json, write_png

SEEDS = (17, 43, 89)


class Conv(nn.Sequential):
    def __init__(self, c, d, k=3, stride=1):
        super().__init__(
            nn.Conv2d(c, d, k, stride, k // 2, bias=False), nn.BatchNorm2d(d), nn.SiLU(inplace=True)
        )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            Conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Local(nn.Module):
    """48 input channels. The output at each 8 by 8 cell is a logit."""

    def __init__(self):
        super().__init__()
        self.seq = nn.Sequential(
            nn.BatchNorm2d(48),
            Conv(48, 24, 1),
            Conv(24, 24),
            Block(24),
            Conv(24, 48, 3, 2),
            Block(48),
            Block(48),
            Conv(48, 24, 1),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        return F.interpolate(self.seq(x), scale_factor=2, mode="bilinear", align_corners=False)[
            :, 0
        ]


def tensor(a):
    return (torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2).float() - 95) / 32


def minibatch(data, rng, count, size):
    xs, ys, ms = [], [], []
    attempts = 0
    while len(xs) < count:
        attempts += 1
        if attempts > 20000:
            raise ValueError("Training masks have insufficient support for the chosen crop size")
        x, y, m = data[rng.integers(len(data))]
        a = rng.integers(0, len(x) - size + 1)
        c = rng.integers(0, x.shape[1] - size + 1)
        if m[a + size // 2, c + size // 2] < 0.5:
            continue
        rot = rng.integers(4)
        flip = rng.choice([-1, 1])
        for ar, dst in zip((x, y, m), (xs, ys, ms)):
            dst.append(np.rot90(ar[a : a + size, c : c + size][::flip], rot))
    v = tensor(np.stack(xs))
    v = v * (0.85 + 0.3 * torch.rand(count, 1, 1, 1)) + 0.15 * torch.randn(count, 1, 1, 1)
    return v, torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))


def optimize(data, seed, steps=3200, batch=8, size=48):
    if steps < 20 or size % 2 or size < 8 or batch < 1 or not data:
        raise ValueError(
            "Need data, at least 20 steps, positive batch and an even crop of 8 or larger"
        )
    if any(min(x.shape[:2]) < size for x, _, _ in data):
        raise ValueError("At least one training image is too small for this crop")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = Local().to(memory_format=torch.channels_last)
    ema = deepcopy(network).eval().requires_grad_(False)
    pairs = [
        (a, b)
        for a, b in zip(ema.state_dict().values(), network.state_dict().values())
        if a.dtype == torch.float32
    ]
    opt = torch.optim.AdamW(network.parameters(), weight_decay=0.01, foreach=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0025, total_steps=steps, pct_start=0.1, cycle_momentum=False
    )
    for step in range(1, steps + 1):
        network.train()
        a, truth, m = minibatch(data, rng, batch, size)
        pred = network(a)
        loss = (
            F.binary_cross_entropy_with_logits(pred, truth, reduction="none") * m
        ).sum() / m.sum()
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 3.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                [a for a, b in pairs], [b for a, b in pairs], max(0.02, 2 / (step + 1))
            )
        if step == 1 or step % 200 == 0 or step == steps:
            print(f"seed {seed}  step {step}/{steps}  loss {loss.item():.5f}", flush=True)
    return ema


def training_set(pairs, modes, normalize):
    data = []
    if not modes or set(modes) - set(MODES):
        raise ValueError("Unknown training mode")
    for cache, label in pairs:
        cache = Path(cache)
        meta = read_json(cache / "cache.json")
        y = reduce(image(label, meta["shape"]), 8).astype("f") / 255
        m = np.load(cache / "mask_8.npy", allow_pickle=False).astype("f")
        if y.shape != m.shape or not (0 < (y * m).sum() < m.sum()):
            raise ValueError("Training requires both ink and background inside the mask")
        for key in modes:
            data.append((features(cache, key, normalize), y, m))
    return data


def fit(pairs, directory, mode="local", normalize=False, seeds=SEEDS, steps=3200, batch=8, size=48):
    """Fit independent readers for a specified input distribution."""
    cv2.setNumThreads(1)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct seeds")
    out = fresh(directory)
    modes = ["raw", "local", "air"] if mode == "mixed" else [mode]
    data = training_set(pairs, modes, normalize)
    meta = {
        "version": __version__,
        "reader": "Local",
        "modes": modes,
        "normalize": normalize,
        "seeds": list(seeds),
        "steps": steps,
        "batch": batch,
        "size": size,
        "train_caches": [digest(Path(c) / "cache.json") for c, l in pairs],
        "train_labels": [digest(l) for c, l in pairs],
        "weights": {},
    }
    for seed in seeds:
        net = optimize(data, seed, steps, batch, size)
        name = f"seed_{int(seed)}.pt"
        torch.save(net.state_dict(), out / name)
        meta["weights"][name] = digest(out / name)
    write_json(out / "model.json", meta)
    return meta


@torch.no_grad()
def infer(model, x, core=384, pad=64):
    if core <= 0 or pad < 16 or core % 8 or pad % 8:
        raise ValueError("Core and halo must use multiples of 8 and halo must be at least 16")
    model.eval()
    h, w = x.shape[:2]
    v = np.empty((h, w), "f")
    for y in range(0, h, core):
        for u in range(0, w, core):
            y0 = max(y - pad, 0)
            u0 = max(u - pad, 0)
            a = tensor(x[None, y0 : y + core + pad, u0 : u + core + pad].copy())
            a = F.pad(a, (0, -a.shape[3] % 8, 0, -a.shape[2] % 8), "replicate")
            values = []
            for j in range(4):
                b = torch.rot90(a, j, (2, 3)).contiguous(memory_format=torch.channels_last)
                p = model(b)
                values.append(torch.rot90(p, -j, (1, 2))[0])
            r = v[y : y + core, u : u + core]
            r[:] = (
                torch.stack(values)
                .mean(0)
                .numpy()[y - y0 : y - y0 + len(r), u - u0 : u - u0 + r.shape[1]]
            )
    return v


def expand(p, shape):
    a = cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    delta = [t - s for t, s in zip(shape, a.shape)]
    if not set(delta) <= {0, 1}:
        raise ValueError("Score map is inconsistent with the mask")
    return np.pad(a, ((0, delta[0]), (0, delta[1])), mode="edge")


def predict(cache, modeldir, directory, mode="local", allow_transfer=False, keep_seeds=False):
    """Freeze weights and running statistics. A mismatched input requires explicit opt-in."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cache, modeldir = Path(cache), Path(modeldir)
    meta = read_json(modeldir / "model.json")
    if mode not in meta["modes"] and not allow_transfer:
        raise ValueError(
            "Input was absent from training. Explicitly enable transfer for this control"
        )
    x = features(cache, mode, meta["normalize"])
    mask = np.load(cache / "mask_4.npy", allow_pickle=False)
    out = fresh(directory)
    predictions = []
    for seed in meta["seeds"]:
        name = f"seed_{int(seed)}.pt"
        if digest(modeldir / name) != meta["weights"][name]:
            raise ValueError("Checkpoint checksum mismatch")
        model = Local().to(memory_format=torch.channels_last)
        model.load_state_dict(
            torch.load(modeldir / name, map_location="cpu", weights_only=True), strict=True
        )
        logits = expand(infer(model, x), mask.shape).astype("float16")
        if not np.isfinite(logits).all():
            raise ArithmeticError("Non-finite reader output")
        if keep_seeds:
            np.save(out / f"seed_{seed}.npy", logits, allow_pickle=False)
        predictions.append(logits.astype("f"))
    p = np.mean(predictions, axis=0)
    p[~mask] = np.nan
    np.save(out / "score.npy", p, allow_pickle=False)
    display = 255 - np.rint(255 / (1 + np.exp(-np.clip(np.nan_to_num(p), -30, 30))))
    write_png(out / "ink.png", np.where(mask, display, 255).astype("uint8"))
    record = {
        "version": __version__,
        "mode": mode,
        "transfer": mode not in meta["modes"],
        "normalization": meta["normalize"],
        "training_modes": meta["modes"],
        "seeds": meta["seeds"],
        "score_sha256": digest(out / "score.npy"),
        "model_sha256": digest(modeldir / "model.json"),
        "cache_sha256": digest(cache / "cache.json"),
    }
    write_json(out / "prediction.json", record)
    return record
