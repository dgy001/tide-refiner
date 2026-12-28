"""Read-only sections of a project-bound, scale-one local CT. Never used by the solver."""
import hashlib
import itertools
from pathlib import Path

import numpy as np

from audit import read, sha
from session import require


def project_contains(project, root):
    for row in read(project)["volumes"]:
        path = row.get("location", "")
        if path and "://" not in path and (project.parent / path).resolve() == root:
            return True
    return False


def sample_grid(plane, side):
    origin, _, basis = plane
    require(np.shape(origin) == (3,) and np.isfinite(origin).all() and np.shape(basis) == (3, 2)
            and np.allclose(basis.T @ basis, np.eye(2), atol=1e-6, rtol=0), "Invalid section frame")
    # XYZ positions of pixel centres, horizontal right and vertical up. Storage is ZYX.
    offset = ((np.arange(side) + .5) / side - .5) * 110.
    xyz = origin + offset[None, :, None] * basis[:, 0] - offset[:, None, None] * basis[:, 1]
    return xyz[..., ::-1].transpose(2, 0, 1)


class Scan:
    def __init__(self, root, context):
        root = Path(root).expanduser().resolve(strict=True)
        if root.name == "0" and (root / ".zarray").is_file():
            root = root.parent
        self.level = root / "0"
        project = Path(context["project"])
        require(project_contains(project, root), "Select the CT volume registered in this VC3D project.")
        meta = read(root / "meta.json")
        require(meta["uuid"] == context["volume"] and meta["format"] == "zarr" and
                meta.get("type") == "vol", "CT and review have different volume IDs or formats.")
        label = " ".join([meta.get("name", ""), meta["uuid"]]).casefold()
        require(not any(s in label for s in ("m7", "prediction", "geometry-only", "geometry only")),
                "Select a grayscale CT volume. Do not use predictions or an empty frame.")
        layout = read(self.level / ".zarray")
        self.shape = np.array([meta["slices"], meta["height"], meta["width"]])
        self.step = np.asarray(layout["chunks"])
        self.separator = layout.get("dimension_separator", ".")
        require(layout["zarr_format"] == 2 and layout["shape"] == self.shape.tolist() and
                self.shape.dtype.kind in "iu" and np.all((self.shape >= 2) & (self.shape <= 1_000_000))
                and layout.get("order") == "C" and self.separator in ("/", ".") and not layout.get("filters")
                and layout["dtype"] in ("|u1", "uint8") and self.step.shape == (3,) and
                self.step.dtype.kind in "iu" and np.all((self.step >= 16) & (self.step <= 512)) and
                self.step.prod() <= 2**25, "Use a scale-one uint8 Zarr v2 CT in ZYX order.")
        self.codec = layout["compressor"]
        require(self.codec is None or self.codec.get("id") in ("blosc", "zstd", "gzip", "zlib"),
                "Unsupported CT compression.")
        self.headers = {p: sha(p) for p in (root / "meta.json", self.level / ".zarray")}
        receipt = root / "coverage.json"
        self.pages = None
        self.low_z = 0
        if receipt.exists():
            record = read(receipt)
            require(record["schema"] == 1 and record["meta"] == self.headers[root / "meta.json"]
                    and record["layout"] == self.headers[self.level / ".zarray"], "Changed CT metadata.")
            self.headers[receipt] = sha(receipt)
            self.low_z = record["low_z"]
            self.pages = record["pages"]
            require(0 <= self.low_z < self.shape[0] and isinstance(self.pages, dict),
                    "Invalid CT coverage receipt.")

    def block(self, cell):
        name = self.separator.join(map(str, cell))
        path = self.level / name
        if self.pages is not None and name not in self.pages:
            return None
        if not path.exists():
            require(self.pages is None, "Recorded CT page is missing.")
            return None
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(self.level.parent)
                and path.stat().st_size <= 2**26, "Invalid CT page.")
        data = path.read_bytes()
        if self.pages is not None:
            require(hashlib.sha256(data).hexdigest() == self.pages[name]["sha256"], "CT page changed.")
        if self.codec:
            import numcodecs
            data = numcodecs.get_codec(self.codec).decode(data)
        require(len(data) == self.step.prod(), "Unexpected CT page size.")
        return np.frombuffer(data, np.uint8).reshape(self.step)

    def sample(self, plane, side=331):
        from scipy.ndimage import map_coordinates

        require(isinstance(side, int) and 1 <= side <= 1024, "Unexpected image size.")
        require(all(sha(p) == expected for p, expected in self.headers.items()), "CT headers changed.")
        coords = sample_grid(plane, side)
        begin = np.maximum(np.floor(coords.min((1, 2))).astype(int), (self.low_z, 0, 0))
        end = np.minimum(np.floor(coords.max((1, 2))).astype(int) + 2, self.shape)
        if np.any(end <= begin):
            return np.full((side, side), -1., np.float32)
        box = np.zeros(end - begin, np.uint8)
        blocks = [range(a, b+1) for a, b in zip(begin // self.step, (end-1) // self.step)]
        for cell in itertools.product(*blocks):
            data = self.block(cell)
            if data is None:
                continue
            at = cell * self.step
            lo, hi = np.maximum(at, begin), np.minimum(at + self.step, end)
            source = tuple(map(slice, lo-at, hi-at))
            target = tuple(map(slice, lo-begin, hi-begin))
            box[target] = data[source]
        local = coords - begin[:, None, None]

        def interpolate(values):
            return map_coordinates(values, local, order=1, output=np.float32, mode="constant", cval=0.)

        # A masked or unknown neighbour cannot provide evidence for a sheet.
        pixels = interpolate(box)
        pixels[interpolate(box > 0) < 1.] = -1
        return pixels


def raster(samples):
    """Fixed grayscale window across all three panes. Crosshatch unsupported regions."""
    image = np.repeat(np.clip(samples, 0, 255).astype("u1")[..., None], 3, axis=-1)
    y, x = np.indices(samples.shape)
    image[samples < 0] = [23, 32, 43]
    image[(samples < 0) & ((x + y) % 12 < 2)] = [65, 67, 78]
    return image
