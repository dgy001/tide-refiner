# Interface and integration

## Input contract

The algorithm starts with a sampled surface volume. Each ray already has a surface point and a normal. The code adjusts the depth along that ray. It leaves the XY parameterization, pixel pitch and normal directions unchanged.

| Input | Requirement |
|---|---|
| CT | 65 planes, ordered ZYX, centered at index 32, single channel, unsigned 8 or 16 bit |
| Depth | Increasing index goes from the material towards a lower-intensity exterior |
| Frame | At least 64 × 64 original pixels. Default training crops require at least 384 × 384 |
| Mask | Papyrus support at input resolution, grayscale 0 and 255 or 0 and 1 |
| Label | Independent binary optical ink tracing in the original frame. Only needed for training and evaluation |
| Calibration | The reported study uses 3.24 µm spacing and the high byte of each 16-bit sample. Match this convention on both sides |

Accepted CT storage formats are a local Zarr array, an array within a Zarr group, a memory-mappable ZYX NPY array, or a local directory of single-plane TIFF or NPY files. Number files `00.tif` through `64.tif`, with exactly one common extension from `.tif`, `.tiff` or `.npy`. The mask and labels are separate images. Grayscale PNG is recommended. Do not use a photograph as the mask.

For a local group whose array at key 0 already meets the ZYX surface contract, run the following.

```sh
surfink prepare layers.zarr features --array 0 --mask support.png
```

For a root array, omit `--array`. OME-Zarr inputs require the correct array and axes to be chosen by the operator. The reader does not select a pyramid level, remove channel or time axes, or determine orientation. A raw tomogram with the same shape is still unsuitable. For compressed TIFF input, install the codec required by tifffile and unpack once with `surfink convert planes unpacked` to avoid repeated decompression.

## Files produced by the reader

| Output | Format and units |
|---|---|
| `*_dz.tif` | Float32 displacements in nominal input layers, YX at stride 4 |
| `*_support.tif` | Float32 heuristic fit support, higher values indicate more local evidence. Values are not probabilities |
| `mask_4.npy`, `mask_8.npy` | Boolean support after area averaging. A cell must exceed 250 on a 0 to 255 scale |
| `local.npy` in a prepared cache | Unsigned 8-bit feature field, YX with 48 channels at stride 8 |
| `local.npy` in a quick rendering | Float32 two-depth contrast at stride 4, with NaN outside the mask |
| `cache.json` | Shape, sampling information and, for a prepared feature bank, content checksums |
| `model.json` and `seed_*.pt` | Training configuration and local tensor state dictionaries, one per seed |
| `score.npy` | Float32 ensemble logits at stride 4. Larger values indicate stronger response. Invalid cells contain NaN |
| `ink.png` | White background, dark ink response. Inverted sigmoid of model scores, rounded to 8 bits |
| `prediction.json` | Training inputs by mode, normalization policy, transfer flag and file digests |

Use the mask to exclude cells outside the fragment, including in offset fields. Do not interpret values across holes as physical observations. When referring to original image pixels, the center of cell (row v, column u) is (4u + 1.5, 4v + 1.5). Discard incomplete far-edge cells. Upsample stride-8 scores by a factor of two with bilinear interpolation and repeat the terminal score once if needed. Absolute sampling depth equals 32 plus the signed displacement. For a physical surface point with normal n, offset the point by n times the displacement times the depth pitch. Check normal direction and coordinate units first.

```python
from pathlib import Path
import numpy as np
import tifffile

out = Path("cache-C")
z = tifffile.imread(out / "local_dz.tif")
valid = np.load(out / "mask_4.npy", allow_pickle=False)
d = np.where(valid, 32.0 + z, np.nan)
print(d.shape, np.nanmedian(d))
```

## How the correction works

The local estimator searches ±10 layers using the difference of two tapered depth lobes. A smoothed fit provides a prior for a second local search. The estimator refines the maximum quadratically and smooths the offset. The air variant uses a ±16 layer search, a clipped gradient-change term and a weak-variation assumption outside the sheet. Both operate on 4 × 4 area means. Both can follow the wrong face when several sheets touch. Support is diagnostic. The algorithm has no topology guarantee.

A flat, texture-free mathematical step exposes a boundary failure of the air variant. It can select −16 even with a visible edge and return zero support. The optional `guarded` mode falls back towards the local estimator as air support drops below 0.25 or the absolute displacement exceeds 15. Use `prepare --modes raw local air guarded` and train a matching `--mode guarded` reader. This separate engineering option has no claim of an ink improvement in the reported experiment. The original air branch remains available for replication.

The reader measures 12 depths from −12 to +10 in steps of two relative to each estimated center. It uses quadratic interpolation and moments of local intensity, orthogonal differences and diagonal texture. A small convolutional network learns a map at stride 8. It uses no alphabet, linguistic prior, optical registration update or test label. A separate optional scan normalization uses every fourth feature cell in both axes and the 16th, 50th and 84th percentiles of valid cells.

## Direct Python calls

```python
from surfink.surface import prepare
from surfink.model import fit, predict
from surfink.scoring import evaluate

prepare("train.npy", "train-cache", mask="train-mask.png", modes=["local"])
prepare("test.npy", "test-cache", mask="test-mask.png", modes=["local"])
fit([("train-cache", "train-label.png")], "model", mode="local")
predict("test-cache", "model", "prediction", mode="local")
metrics, _ = evaluate("test-cache", "reference.png", "prediction")
print(metrics["after"]["ap"])
```

Use only trusted local files and trained checkpoints. The reference implementation uses CPU PyTorch. Actual sampling corrects an existing surface volume. No meshing, hidden-sheet segmentation, annotation tool or remote service is required.
