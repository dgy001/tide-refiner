"""Small single-plane TIFF adapter for environments already shipping Pillow/libtiff."""
import numpy as np
from PIL import Image


def imread(path, maxworkers=1):
    with Image.open(path) as image:
        if image.format != "TIFF" or image.n_frames != 1 or len(image.getbands()) != 1:
            raise ValueError(f"Expected a single grayscale TIFF: {path}")
        return np.array(image)


def imwrite(path, array, metadata=None):
    Image.fromarray(array).save(path, format="TIFF")
    saved = imread(path)
    if saved.dtype != array.dtype or saved.shape != array.shape or saved.tobytes() != array.tobytes():
        raise ValueError(f"Lossy TIFF conversion: {path}")
