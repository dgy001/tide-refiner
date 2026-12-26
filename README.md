# TIDE 0.4 · Refit neighboring papyrus turns on the same grid

TIDE moves a rolled surface **after spiral normalization and before rendering**. Supply a TIFXYZ and a registered binary surface prediction. It writes a new TIFXYZ, keeping the input grid and valid vertices. An operator can compare the same material location in both drafts before deciding what to render. The CPU fit requires no new training or ink labels.

[**Download the complete MIT source kit**](https://github.com/dgy001/tide-refiner/raw/refs/heads/main/TIDE-0.4-Software.zip) · [Offline viewer](index.html) · [How the solver works](#how-the-solver-works) · [Apply it to your own surface](#your-own-surface) · [Credits and data terms](NOTICES.md)

## Quick start

[Download TIDE-0.4-Software.zip](https://github.com/dgy001/tide-refiner/raw/refs/heads/main/TIDE-0.4-Software.zip) and extract it. The ZIP contains the full readable Python and C++ sources, upstream code with licenses, offline demo, PHercParis4 fetcher and viewer. All file paths in the instructions below refer to its extracted root. Open `docs/index.html` for the interactive example. The repository front page is a distribution mirror.

```sh
unzip TIDE-0.4-Software.zip
cd TIDE-0.4-Software
```

Use 64-bit Python 3.12 and a C++17 compiler named `c++` on a little-endian system. Tested on Apple Silicon macOS. Linux is unverified. Run from the extracted source directory. Initial dependency installation may need the network. Keep a few GiB free for scratch space and use a new destination each time.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-tested.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -Bu tide04.py test
python -Bu demo.py ../trial
```

The test command verifies the source inventory and exercises contact, motion and validity cases. The demo command generates a synthetic three-turn spiral, a binary prediction with a gap, and two independent outputs from the same observations. Local C++ compilation can take a few minutes on first use. Open `../trial/index.html` to inspect every row, or open the precomputed HTML (`docs/index.html`) locally. Neither test needs internet access.

| Synthetic grid · 2,030 vertices | Input | Sharp | TIDE |
|---|---:|---:|---:|
| Mean distance from known position in 3D, voxels ↓ | 3.181 | 0.272 | 0.387 |

Sharp has the lower error on this simple case. This is a functional test. Real surfaces can include competing sheets, folds and defects absent from the simulation.

## PHercParis4 on your machine

The software distribution contains **no scan tiles, prediction packets, real surfaces, reference points or CT images**. Read the [scan conditions](https://scrollprize.org/data_browser/PHercParis4) and [data terms](NOTICES.md) first. Run this optional network step only if you have permission to use the data. It retrieves small regions directly from the official public source.

```sh
python -Bu paris4.py ../paris4 --fetch --ct
```

1. The script checks byte ranges and SHA-256 digests for a 16 × 64 Gen19 crop, then measures the registered PS2 binary prediction (scan 20260411134726, level 2). Both fits use the same samples. CT is read only after fitting. Budget roughly 100 MB of transfer before retries.
2. Open `../paris4/comparison.html` locally. Compare the fibers in the three aligned views. Follow each intersection across three XY planes, then hide the overlays. Does a trace follow a different sheet? Which draft would you keep? Check the corresponding TIFXYZ folders named `input`, `sharp` and `tide` with the `.tifxyz` suffix.
3. The small patch tests the pipeline and may lack adjacent turns. For the wider 48 × 2,560 strip run `python -Bu paris4.py ../wide --fetch --window low2 --ct`. Budget about 0.9 GB before retries. Both runs show the same central field at row 824, column 12,032. Boundary context differs. This wider strip was selected for a large observed gain in an earlier six-strip study. It is a favorable example.

If CT access alone fails, retry with `python -Bu local_view.py ../paris4 --fetch-ct` after verifying both outputs exist. The three central views are **local refits**. They do not reproduce whole-chart statistics. Do not upload the generated files or post newly readable text. [Source keys and attribution](NOTICES.md)

## Your own surface

```sh
python -Bu demo.py ../pair --input /path/draft.tifxyz --source /path/prediction.zarr/2 --hand 1
```

For TIDE alone use `python -Bu tide04.py fit /path/draft.tifxyz ../new.tifxyz --source /path/prediction.zarr/2 --work ../job --hand 1`. Use separate fresh directories outside the inputs. The pair driver loads all three charts for a consistency check. Prefer the single-fit CLI for very large surfaces.

- Use float32 x.tif, y.tif and z.tif on a common grid with reciprocal pitch in meta.json:scale. Mark holes with −1. Use roughly 20 voxels per cell at 9–10 μm resolution. Increasing columns should advance through turns along row tangent × column tangent for hand +1. Reverse the flag for the opposite orientation.
- Supply a complete C-order uint8 Zarr v2 level in ZYX order with matching origin, units and voxel centers. Nonzero means foreground. Raw CT and unthresholded probabilities are inappropriate. Missing chunks are treated as background, so check completeness.
- Compare in the same registered frame before rendering. Keep the original, watch for motion near folds and avoid copying old sampled channels onto moved positions. No GUI integration or automatic merge is included.

## How the solver works

The phase solver (`src/tide/phase.cpp`) compares normal profiles along a sheet and between neighboring turns. Ownership (`src/tide/ownership.cpp`) discounts evidence better explained by another turn. The edge fit (`src/tide/ribbon.cpp`) uses measurements between vertices. A projection (`fence/reef.cpp`) and motion limits (`fence/ratchet.cpp`) restrict local edits. The final acceptance step (`fence/passport.py`) reopens the output, tests both triangle splits and preserves support. Existing crossings can persist or deepen. Endpoint checks cannot certify sheet identity or a crossing-free path.

Sharp adapts Erwin Nieuwlaar’s PHerc343 normal snap with σ = 0.55, the same prediction, common guard and final constraints. It is a matched control for this stage. The comparison cannot rank complete unwrapping pipelines. No claim of recovered text or measured labor savings is made.

## Validation and feedback

On macOS the synthetic test and direct-source small crop both produced separate surfaces. The wider strip was also refitted from archived measurements, with both outputs matching the saved XYZ planes byte for byte. No fresh network replay of the full chart is claimed. For a report include the input type, hand, UV location, operating system, compiler, elapsed time and which draft you would keep, including neither. Redact private paths and avoid posting data.

Original software is [MIT](LICENSE). Preserve [upstream licenses](NOTICES.md). Development, experiments and writing used substantial AI assistance.

## Source integrity

The SHA-256 of the software ZIP is `2b3c21bfb21ac7bbe78e6b4ff320de4516d1cfd17551704355a6c9864a4f2b1f`. The included `SHA256SUMS` file covers each unpacked source and viewer file.
