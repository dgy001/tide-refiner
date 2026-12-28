"""Compare two material-aligned TIFXYZ grids at float32 precision, without resampling."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit import digest, geometry, tifffile
from session import require


def difference(a, b, allowed=None):
    require(a.shape == b.shape and a.dtype == b.dtype == np.float32 and
            np.array_equal(a[..., 0] >= 0, b[..., 0] >= 0), "Material support differs")
    changed = (a.view(np.uint32) != b.view(np.uint32)).any(2)
    if allowed is not None:
        require(allowed.dtype == np.bool_ and allowed.shape == a.shape[:2], "Misaligned scope")
    lengths = np.linalg.norm(a.astype(np.float64) - b, axis=2)
    mask_lengths = lengths[changed]
    maximum = None
    if changed.any():
        i, j = np.unravel_index(np.where(changed, lengths, -1).argmax(), lengths.shape)
        maximum = dict(row=int(i), column=int(j), left=a[i, j].tolist(), right=b[i, j].tolist())
    return dict(left=digest(a), right=digest(b), valid=int((a[..., 0] >= 0).sum()),
                vertices=int(changed.sum()), equal=not changed.any(),
                outside=None if allowed is None else int((changed & ~allowed).sum()),
                max_vox=float(lengths.max()), worst=maximum,
                rms_valid_vox=float(np.sqrt(np.mean(lengths[a[..., 0] >= 0] ** 2))),
                p95_changed_vox=float(np.percentile(mask_lengths, 95)) if maximum else 0.)


def compare(left, right, mask=None):
    meta, a = geometry(left)
    other, b = geometry(right)
    for field in ("coordinates", "coordinate_binding"):
        if field in meta and field in other:
            require(meta[field] == other[field], "Different coordinate frames")
    allowed = None
    if mask is not None:
        data = tifffile.imread(mask)
        require(data.dtype.kind in "bui", "Expected an integer permission map")
        allowed = data > 0
    result = difference(a, b, allowed)
    # Keep hidden values and optional validity planes separate from effective solver inputs.
    raw, layouts = {}, {}
    for channel in ("x", "y", "z", "mask"):
        paths = [p / (channel + ".tif") for p in (left, right)]
        planes = [tifffile.imread(path) if path.is_file() else None for path in paths]
        raw[channel] = [digest(p) if p is not None else None for p in planes]
        layouts[channel] = [dict(dtype=p.dtype.str, shape=list(p.shape)) if p is not None else None
                            for p in planes]
    return dict(**result, raw_planes=raw, layouts=layouts,
                same_raw=all(x == y for table in (raw, layouts) for x, y in table.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--mask", type=Path)
    options = parser.parse_args()
    report = compare(options.left, options.right, options.mask)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["equal"] and report["same_raw"] else 1)
