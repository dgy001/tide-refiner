"""Read user-provided ZYX surface volumes. No discovery, download or upload."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile


def digest(file):
    result = hashlib.sha256()
    with Path(file).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(file, value):
    Path(file).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def fresh(path):
    directory = Path(path)
    directory.mkdir(exist_ok=True, parents=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {directory}")
    return directory


def image(file, shape):
    """8-bit grayscale mask or label at input resolution. Accept {0,1} and {0,255}."""
    a = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if a is None or a.shape != tuple(shape):
        raise ValueError(f"Expected a grayscale image of shape {tuple(shape)}: {file}")
    if a.max() == 1:
        a = a * 255
    return a


def write_png(file, array):
    if not cv2.imwrite(str(file), array):
        raise OSError(f"Could not write {file}")


def reduce(a, factor):
    """Crop incomplete cells at the far edges, then compute area averages."""
    h, w = a.shape[:2]
    return cv2.resize(
        a[: h // factor * factor, : w // factor * factor],
        (w // factor, h // factor),
        interpolation=cv2.INTER_AREA,
    )


def to_byte(a):
    if a.dtype.kind != "u" or a.dtype.itemsize not in (1, 2):
        raise ValueError("CT must be uint8 or uint16")
    return a if a.dtype.itemsize == 1 else (a >> 8).astype(np.uint8)


class Volume:
    """A local directory of 65 planes or a single local ZYX array."""

    def __init__(self, source, array=None):
        source = Path(source)
        self.data = None
        self.files = None
        if not source.exists():
            raise FileNotFoundError(source)
        if source.is_file() and source.suffix.lower() == ".npy":
            self.data = np.load(source, mmap_mode="r", allow_pickle=False)
        elif source.is_dir() and (
            array is not None
            or source.suffix == ".zarr"
            or any((source / n).is_file() for n in (".zarray", "zarr.json", ".zgroup"))
        ):
            try:
                import zarr
            except ImportError as e:
                raise ImportError("Install the zarr extra for this input") from e
            z = zarr.open(str(source), mode="r")
            self.data = z if not array else z[array]
        elif source.is_dir():
            choices = []
            for ext in (".tif", ".tiff", ".npy"):
                files = [source / f"{i:02d}{ext}" for i in range(65)]
                if all(p.is_file() for p in files):
                    choices.append(files)
            if len(choices) != 1:
                raise ValueError(
                    "Need exactly one sequence named 00 through 64 with .tif, .tiff or .npy"
                )
            self.files = choices[0]
            if self.files[0].suffix == ".npy":
                self.data = [np.load(p, mmap_mode="r", allow_pickle=False) for p in self.files]
                if not all(
                    v.shape == self.data[0].shape and v.dtype == self.data[0].dtype
                    for v in self.data
                ):
                    raise ValueError("Inconsistent NPY plane shapes or types")
        else:
            raise ValueError("Use a ZYX NPY array, a local Zarr array or a layer directory")
        if self.data is not None and not isinstance(self.data, list):
            dims = getattr(self.data, "shape", ())
            if len(dims) != 3 or dims[0] != 65:
                raise ValueError("Expected a ZYX array of shape (65, height, width)")
            self.shape = tuple(map(int, dims[1:]))
            self.dtype = np.dtype(self.data.dtype)
        else:
            frame = self._frame(32)
            self.shape = frame.shape
            self.dtype = frame.dtype
        if len(self.shape) != 2 or min(self.shape) < 64:
            raise ValueError("Expected two in-plane dimensions of at least 64 pixels")
        to_byte(np.empty(0, self.dtype))
        if self.data is None:
            # Fail before doing any computation on a malformed TIFF series.
            for file in self.files:
                with tifffile.TiffFile(file) as tif:
                    if (
                        len(tif.pages) != 1
                        or tif.pages[0].shape != self.shape
                        or tif.pages[0].dtype != self.dtype
                    ):
                        raise ValueError(f"Inconsistent TIFF layer: {file}")

    def _frame(self, z):
        if self.data is None:
            return tifffile.imread(self.files[z])
        return self.data[z]

    def strip(self, z, start=0, stop=None):
        if not 0 <= z < 65 or not 0 <= start < (stop or self.shape[0]) <= self.shape[0]:
            raise ValueError("Slice outside volume")
        if self.data is not None and not isinstance(self.data, list):
            return to_byte(np.asarray(self.data[z, start:stop, :]))
        if self.data is None:
            try:
                a = tifffile.memmap(self.files[z], mode="r")
            except ValueError:
                a = self._frame(z)
        else:
            a = self.data[z]
        return to_byte(a[start:stop])


def convert(source, destination, array=None):
    """Optional one-pass unpack of compressed TIFF planes for later random access."""
    volume = Volume(source, array)
    out = fresh(destination)
    for j in range(65):
        np.save(out / f"{j:02}.npy", volume.strip(j), allow_pickle=False)
    write_json(
        out / "conversion.json",
        {
            "shape": [65, *volume.shape],
            "input_dtype": str(volume.dtype),
            "output_dtype": "uint8",
            "rule": "high byte" if volume.dtype.itemsize == 2 else "identity",
        },
    )
