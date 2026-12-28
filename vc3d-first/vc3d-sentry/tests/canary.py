"""An invented bent strip, with no volume, references or recorded chart coordinates."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from audit import inspect, tifffile, write
from backend import solve

EXPECTED = "c528c363e0267780049219cb1c17d3061fc77806bc3b2a31fd122e9b02cc4000"


def inputs(root):
    r, c = np.indices((6, 6))
    a = np.stack([100 + 20*c, 90 + 20*r, 80 + c*r/128], 2)
    b = a + [4.25, 2.75, -.07]
    b[:, :, 2] += c * .035
    pairs = np.concatenate((a, np.full((6, 2, 3), -1), b), 1).astype("<f4")
    proposal = pairs.copy()
    proposal[1:5, 2:5, 2] += 1.15
    proposal[1:4, 9:13, 0] -= 2.5
    for name, values in (("original", pairs), ("proposal", proposal)):
        dest = root / name
        dest.mkdir()
        write(dest / "meta.json", dict(format="tifxyz", type="seg", scale=[.05, .05]))
        for i, channel in enumerate("xyz"):
            tifffile.imwrite(dest / f"{channel}.tif", values[..., i].copy(), metadata=None)
    tifffile.imwrite(root / "permission.tif", (pairs[..., 0] >= 0).astype("u1"), metadata=None)


def run(root, packet, cache, policy="portable"):
    inputs(root)
    key = solve(packet, cache, root / "original", root / "proposal", root / "audit",
                root / "permission.tif", "first", policy)
    data, _ = inspect(root, key, "first", None)
    return data


if __name__ == "__main__":
    root, packet, cache = (Path(a).resolve() for a in sys.argv[1:4])
    root.mkdir()
    print(run(root, packet, cache))
