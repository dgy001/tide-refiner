"""Two regularized, multiscale normal-offset fits and CT-only texture extraction."""

from pathlib import Path

import cv2
import numpy as np
import tifffile

from . import __version__
from .volume import Volume, digest, fresh, image, read_json, reduce, write_json

MODES = ("raw", "local", "air", "fraction", "shifted", "guarded")
DEFAULTS = MODES[:3]


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def peak(score, idx):
    """Sub-layer location of a discrete maximum, bounded to half a layer."""
    k = score.argmax(2)

    def at(j):
        return np.take_along_axis(score, j[:, :, None], 2)[:, :, 0]

    v = at(k)
    left = at(np.maximum(k - 1, 0))
    right = at(np.minimum(k + 1, len(idx) - 1))
    frac = np.clip((right - left) * 0.5 / np.maximum(1, 2 * v - left - right), -0.5, 0.5)
    return idx[k] + frac, v


def local_fit(x):
    """The central slice is index 22 of a 44-slice strip starting at layer 10."""
    a = x[:, :, 7:38].astype("f")

    def lobe(j):
        return (
            a[:, :, j : j + 21]
            + 2 * a[:, :, j + 1 : j + 22]
            + 3 * a[:, :, j + 2 : j + 23]
            + 2 * a[:, :, j + 3 : j + 24]
            + a[:, :, j + 4 : j + 25]
        ) / 9

    p = np.clip(lobe(0) - lobe(6), -70, 155)
    idx = np.arange(-10, 11, dtype="f")

    def step(sigma, prior, penalty):
        score = blur(p, sigma) - penalty * (idx - prior[:, :, None]) ** 2
        value, height = peak(score, idx)
        w = np.clip((height - 4) / 32, 0, 1)
        return value * w + prior * (1 - w), w

    coarse, _ = step(3, np.full(x.shape[:2], -1, dtype="f"), 0.34)
    fine, support = step(0.65, blur(coarse, 1.7), 0.82)
    return blur(fine, 0.55), support


def air_fit(x):
    """Wider search. A low variation outer tail helps select the exposed face."""
    a = x.astype("f")
    change = np.minimum(13, np.abs(np.diff(a, axis=2))) - 3.7
    prefix = np.cumsum(change, axis=2)[:, :, 9:42]
    p = (
        a[:, :, 2:35]
        + a[:, :, 3:36]
        + a[:, :, 4:37]
        - a[:, :, 8:41]
        - a[:, :, 9:42]
        - a[:, :, 10:43]
    ) / 3
    idx = np.arange(-16, 17, dtype="f")
    b = np.clip(p, -30, 100)
    coarse_score = blur(0.68 * b + 1.6 * prefix, 2.4) - 0.065 * (idx + 1) ** 2
    coarse = blur(idx[coarse_score.argmax(2)], 1.5)
    fine_score = blur(0.83 * b + 0.65 * prefix, 0.72) - 0.48 * (idx - coarse[:, :, None]) ** 2
    base = blur(idx[fine_score.argmax(2)], 0.82)
    fine, height = peak(blur(p, 0.42) - 0.95 * (idx - base[:, :, None]) ** 2, idx)
    w = np.clip((height - 5) / 30, 0, 1)
    z = blur(base + w * (fine - base), 0.49)
    support = np.clip((blur(np.ptp(x, axis=2).astype("f"), 1.1) - 18) / 24, 0, 1)
    return np.clip(z, -16, 16) * support, w * support


def central(volume):
    h, w = volume.shape
    x = np.empty((h // 4, w // 4, 44), dtype="uint8")
    for j in range(44):
        x[:, :, j] = reduce(volume.strip(10 + j), 4)
    return x


def guarded(local, air, support):
    """Use the local estimator when the air fit is unsupported or saturated.

    This optional engineering variant is separate from the benchmark branches.
    A soft ramp limits jumps as support tends to zero or depth hits the limit.
    """
    trust = np.clip(support * 4, 0, 1) * np.clip(16 - np.abs(air), 0, 1)
    return trust * air + (1 - trust) * local


def field(x, method):
    if x.ndim != 3 or x.shape[-1] != 44 or x.dtype != np.uint8:
        raise ValueError("Expected a 44-plane uint8 strip")
    if method == "local":
        rows, pad, fit = 192, 32, local_fit
    elif method == "air":
        rows, pad, fit = 128, 24, air_fit
    else:
        raise ValueError("Unknown surface fit")
    z = np.empty(x.shape[:2], "f")
    weight = np.empty_like(z)
    for y in range(0, len(x), rows):
        start = max(0, y - pad)
        end = min(len(x), y + rows)
        for out, v in zip((z, weight), fit(x[start : end + pad])):
            out[y:end] = v[y - start : end - start]
    if not np.isfinite(z).all() or np.abs(z).max() > 16:
        raise ArithmeticError("Invalid depth displacement")
    return z, weight


def moments(x, z):
    """Per 8x8 cell, measure 12 depths with four texture statistics.

    x uses 2x2 area means of planes 2..61, z uses 4x4 cells. All samples
    have full measured support. Each small block shares one normal offset.
    """
    # Translate to the 60-plane strip before rounding the depth.
    z = z + 8
    a = np.rint(z).astype("i")
    t = (z - a.astype("f"))[..., None]
    idx = a[..., None] + np.arange(10, 34, 2, dtype="i")
    if idx.min() < 1 or idx.max() + 1 >= x.shape[-1]:
        raise ValueError("Insufficient normal depth support")
    values = []
    for dy in range(2):
        for dx in range(2):
            b = x[dy::2, dx::2]
            prev, mid, nxt = [np.take_along_axis(b, idx + j, 2).astype("f") for j in (-1, 0, 1)]
            values.append(mid + 0.5 * t * ((nxt - prev) + t * (nxt + prev - 2 * mid)))
    mean = sum(values) * 0.25
    top = (values[0] - values[1]) * 0.5
    bottom = (values[2] - values[3]) * 0.5
    gx = top + bottom
    gy = (values[0] + values[1] - values[2] - values[3]) * 0.5
    diag = top - bottom

    def pool(v):
        return (v[::2, ::2] + v[::2, 1::2] + v[1::2, ::2] + v[1::2, 1::2]) * 0.25

    avg = pool(mean)
    sd = np.sqrt(np.maximum(0, pool(mean**2) - avg**2))
    e = np.sqrt(pool(gx * gx + gy * gy))
    d = np.sqrt(pool(diag * diag))
    features = np.concatenate([avg, sd * 2 + 55, e * 1.5 + 55, d * 4 + 55], 2)
    return np.clip(np.rint(features), 0, 255).astype("uint8")


def feature_bank(volume, offsets, directory):
    h, w = [n // 8 * 2 for n in volume.shape]
    outputs = {
        k: np.lib.format.open_memmap(
            directory / f"{k}.npy", mode="w+", dtype="uint8", shape=(h // 2, w // 2, 48)
        )
        for k in offsets
    }
    for y in range(0, h, 72):
        end = min(y + 72, h)
        x = np.stack(
            [reduce(volume.strip(j, y * 4, end * 4)[:, : w * 4], 2) for j in range(2, 62)], -1
        )
        for key, z in offsets.items():
            outputs[key][y // 2 : end // 2] = moments(x, z[y:end, :w])
    for out in outputs.values():
        out.flush()


def prepare(source, directory, mask=None, modes=DEFAULTS, array=None):
    """Use papyrus support and actual surface CT only. No ink or IR arguments."""
    cv2.setNumThreads(1)
    modes = list(modes)
    if not modes or set(modes) - set(MODES) or len(set(modes)) != len(modes):
        raise ValueError("Specify one or more unique sampling methods")
    volume = Volume(source, array)
    out = fresh(directory)
    m = image(mask, volume.shape) if mask else np.full(volume.shape, 255, np.uint8)
    count = {}
    for factor in (4, 8):
        valid = reduce(m, factor) > 250
        count[str(factor)] = int(valid.sum())
        if not valid.any():
            raise ValueError("Mask has no valid cells")
        np.save(out / f"mask_{factor}.npy", valid, allow_pickle=False)
    fields = {}
    if "raw" in modes:
        fields["raw"] = np.zeros((volume.shape[0] // 4, volume.shape[1] // 4), "f")
    if set(modes) - {"raw"}:
        x = central(volume)
        if set(modes) & {"local", "fraction", "shifted", "guarded"}:
            z, s = field(x, "local")
            if "local" in modes:
                fields["local"] = z
                tifffile.imwrite(out / "local_support.tif", s)
            if "fraction" in modes:
                fields["fraction"] = z - np.rint(z)
            if "shifted" in modes:
                fields["shifted"] = np.roll(z, (73, 119), axis=(0, 1))
        if set(modes) & {"air", "guarded"}:
            air, strength = field(x, "air")
            if "air" in modes:
                fields["air"] = air
            tifffile.imwrite(out / "air_support.tif", strength)
            if "guarded" in modes:
                fields["guarded"] = guarded(z, air, strength)
        del x
    for key, z in fields.items():
        tifffile.imwrite(out / f"{key}_dz.tif", z)
    feature_bank(volume, fields, out)
    hashes = {p.name: digest(p) for p in sorted(out.iterdir())}
    info = {
        "version": __version__,
        "shape": list(volume.shape),
        "sample_step": 4,
        "modes": modes,
        "center": 32,
        "eligible": count,
        "dtype": str(volume.dtype),
        "sha256": hashes,
    }
    write_json(out / "cache.json", info)
    return info


def features(cache, mode, normalize=False):
    cache = Path(cache)
    info = read_json(cache / "cache.json")
    if mode not in MODES or mode not in info["modes"]:
        raise ValueError(f"Sampling mode {mode} missing from feature cache")
    x = np.load(cache / f"{mode}.npy", mmap_mode="r", allow_pickle=False)
    expected = tuple(q // 8 for q in info["shape"]) + (48,)
    if x.dtype != np.uint8 or x.shape != expected:
        raise ValueError("Unexpected feature shape or dtype")
    if not normalize:
        return x
    mask = np.load(cache / "mask_8.npy", allow_pickle=False)
    sample = x[::4, ::4][mask[::4, ::4]]
    if not len(sample):
        raise ValueError("Empty scan normalization sample")
    low, mid, high = np.percentile(sample, [16, 50, 84], axis=0).astype("f")
    scale = 30 / np.maximum(2, (high - low) * 0.5)
    out = np.empty_like(x)
    for j in range(0, len(x), 128):
        v = x[j : j + 128]
        out[j : j + 128] = np.clip(np.rint((v - mid) * scale + 95), 0, 255)
    return out
