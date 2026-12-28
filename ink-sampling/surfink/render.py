"""Use raw CT profiles without a learned checkpoint."""

from pathlib import Path

import cv2
import numpy as np
import tifffile

from .surface import blur, central, field
from .volume import (
    Volume,
    digest,
    fresh,
    image,
    read_json,
    reduce,
    write_json,
    write_png,
)


def sample(x, z, offset):
    depth = z + (22 + offset)
    n = depth.astype(np.int32)
    if n.min() < 0 or n.max() + 1 >= x.shape[-1]:
        raise ValueError("Depth outside real sampling support")
    t = depth - n.astype("f")
    a = np.take_along_axis(x, n[..., None], 2)[:, :, 0].astype("f")
    b = np.take_along_axis(x, (n + 1)[..., None], 2)[:, :, 0]
    return a + (b - a) * t


def geometry(x, m):
    """Hide one ray in four before fitting. This is an internal CT proxy."""
    held = cv2.erode(m.astype("uint8"), np.ones((9, 9), "uint8")) > 0
    held[1::2] = False
    held[:, 1::2] = False
    held[[0, -1]] = False
    held[:, [0, -1]] = False
    v, u = np.nonzero(held)
    t = x[v, u].astype("f")
    edge = t[:, 8:33] - t[:, 12:37]
    k = edge.argmax(1)
    ok = (k > 0) & (k < 24) & (edge.max(1) > 32)
    if not ok.any():
        raise ValueError("No eligible falling edges in the held-out columns")
    q = x.copy()
    q[v, u] = (x[v - 1, u].astype("uint16") + x[v + 1, u] + x[v, u - 1] + x[v, u + 1] + 2) // 4
    result = {"candidates": len(v), "used": int(ok.sum())}
    for key in ("raw", "local", "air"):
        z = 0 if key == "raw" else field(q, key)[0][v[ok], u[ok]]
        e = np.abs((k[ok] - 12) - z)
        result[key] = {"mae": float(e.mean()), "within_two": float((e <= 2).mean())}
    return result


def quick(source, directory, mask=None, array=None, check=False):
    """Make matched CT contrast renderings and offset fields in one pass."""
    cv2.setNumThreads(1)
    volume = Volume(source, array)
    out = fresh(directory)
    x = central(volume)
    m = reduce(image(mask, volume.shape), 4) > 250 if mask else np.ones(x.shape[:2], bool)
    if not m.any():
        raise ValueError("Empty mask")
    np.save(out / "mask_4.npy", m, allow_pickle=False)
    write_json(
        out / "cache.json",
        {"shape": list(volume.shape), "sample_step": 4, "center": 32, "modes": []},
    )
    fields = {"raw": np.zeros(m.shape, "f"), "global": np.full(m.shape, -3, "f")}
    for key in ("local", "air"):
        z, s = field(x, key)
        fields[key] = z
        tifffile.imwrite(out / f"{key}_support.tif", s)
    views = []
    for name, z in fields.items():
        tifffile.imwrite(out / f"{name}_dz.tif", z)
        a = sample(x, z, -3) - sample(x, z, 3)
        p = blur(a, 4).astype("float16").astype("f")
        p[~m] = np.nan
        np.save(out / f"{name}.npy", p, allow_pickle=False)
        # Fixed display range across all methods. No optical information.
        screen = np.clip(np.rint(230 - 2 * np.nan_to_num(p)), 0, 255)
        view = np.where(m, screen, 255).astype("uint8")
        write_png(out / f"{name}.png", view)
        views.append(view)
    write_png(out / "comparison.png", np.concatenate(views, 1))
    meta = {
        "columns": list(fields),
        "shape": list(m.shape),
        "units": "CT high-byte difference",
        "ink_probability": False,
    }
    if check:
        meta["held_out_edge"] = geometry(x, m)
    write_json(out / "render.json", meta)
    return meta


def compare(cache, before, after, file, labels=None):
    """Create a local full-field comparison with optional optical labels, always last."""
    cache = Path(cache)
    m = np.load(cache / "mask_4.npy", allow_pickle=False)
    meta = read_json(cache / "cache.json")
    panels = []
    for directory, title in [(before, "A  reference"), (after, "B  candidate")]:
        path = Path(directory)
        rec = read_json(path / "prediction.json")
        if rec["cache_sha256"] != digest(cache / "cache.json") or rec["score_sha256"] != digest(
            path / "score.npy"
        ):
            raise ValueError("Cache or prediction mismatch")
        v = np.load(path / "score.npy", allow_pickle=False)
        if v.shape != m.shape or not np.isfinite(v[m]).all():
            raise ValueError("Invalid scores")
        a = 255 - np.rint(255 / (1 + np.exp(-np.clip(np.nan_to_num(v), -30, 30))))
        panels.append((title, np.where(m, a, 255).astype("uint8")))
    if labels:
        y = reduce(image(labels, meta["shape"]), 4) > 127
        panels.append(("C  optical label", np.where(m & y, 0, 255).astype("uint8")))

    def tagged(name, v):
        a = cv2.copyMakeBorder(v, 60, 10, 6, 6, cv2.BORDER_CONSTANT, value=255)
        scale = min(1.1, a.shape[1] / 350)
        cv2.putText(a, name, (6, 37), cv2.FONT_HERSHEY_SIMPLEX, scale, 16, 2, cv2.LINE_AA)
        return a

    target = Path(file)
    if target.exists() or target.suffix.lower() != ".png":
        raise ValueError("Use a new PNG destination")
    write_png(target, np.concatenate([tagged(*x) for x in panels], axis=1))
