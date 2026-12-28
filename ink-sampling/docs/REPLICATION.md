# Replicating the held-out surface experiment

## Setup

Use a new working directory and your own authorized inputs. Prefer a local disk. Install the source package with the reader extra. For an offline install with dependencies and a recent setuptools already present, run the following in the extracted source directory.

```sh
python -m pip install --no-index --no-deps --no-build-isolation .
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
python -m unittest discover -s tests -v
```

The reference CPU run used Python 3.12.14, NumPy 2.3.5, opencv-python-headless 5.1.0.95, tifffile 2026.12.12 and PyTorch 2.16.0+cpu on Linux. These versions describe one run. Different convolution libraries and hardware can change learned weights. Start by verifying dimensions and class counts.

A smoke test uses generated numbers. It trains for 20 steps, keeps test labels absent during prediction, tries a prohibited input mismatch, evaluates after adding labels and checks that a modified prediction fails verification. No fixture contributes to any table.

## Identify the surfaces by specimen

Use the exposed surface with 65 layers and nominal pitch 3.24 micrometers. Use the matching full-size support mask and registered optical tracing. Dimensions are height by width before binning. Neither scan names nor fragment numbers alone establish comparability.

| ID | Specimen | Energy | Dimensions | Role |
|---|---|---:|---:|---|
| F1 | P.Herc. Paris 2 fr. 47 | 54 keV | 8181 × 6330 | development and training |
| F2 | P.Herc. Paris 2 fr. 143 | 54 keV | 14830 × 9506 | development and training |
| F3 | P.Herc. Paris 1 fr. 34 | 54 keV | 7606 × 5249 | primary |
| F4 | P.Herc. Paris 1 fr. 39 | 54 keV | 9791 × 6064 | primary |
| F5 | P.Herc. 1667 Cr. 1 fr. 3 | 70 keV | 7309 × 4560 | additional |
| F6 | P.Herc. 51 Cr. 4 fr. 8 | 53 keV | 8853 × 6205 | additional |

## Predict before revealing the references

Copy `examples/plan.json` next to your input directories. Edit paths once before starting. They are relative to that JSON file. The example assumes one numbered layer directory, one support mask and one optical tracing per specimen. Only training labels must exist initially. Leave all four evaluation tracings unavailable until the build finishes. No infrared photograph is needed.

```sh
surfink build plan.json experiment
surfink evaluate plan.json experiment
surfink evaluate plan.json experiment --block 1024
```

`build` trains raw and locally corrected models with identical budgets, then also transfers the raw-only reader to the local input. This final transfer was devised after the original experiment. The implementation now generates it before scoring. `build` records per-seed score maps and SHA-256 hashes in `predictions.json`. Store its digest before introducing evaluation labels. The local digest supports file integrity checks. It cannot attest to the date of a run.

`evaluate` verifies the input plan and recorded predictions before reading optical labels. Results go to `results_512_1500/summary.csv` and `metrics.json` inside that output subdirectory. The default 512 and optional 1024 refer to input pixels. Use `--rounds 0` for very small fields where resampling can draw only background. An interval requires two classes and more than one spatial block. Never treat tiles as independent historical specimens.

For all texture controls, choose another empty directory.

```sh
surfink build plan.json controls --full
surfink evaluate plan.json controls
```

This second run includes the air-side, fractional-only, shifted, mixed-input and scan-normalized models. The primary build trains six networks, the full build 27. Both use 3200 optimization steps, seeds 17, 43 and 89, batch size 8 and 48 × 48 feature cells per patch. A CPU run can take hours. Allow several gigabytes of memory and free space in addition to inputs. The six uncompressed 8-bit input stacks alone occupy about 23 GiB. Small trials with `--steps 100 --seeds 17` are useful for integration only. Each run requires a new empty output directory. The software never removes a prior run.

## Reproduce one failure deliberately

After the three `prepare` commands in the README, train a second model on the raw stack. Use the same training set. Freeze every weight and running statistic. Change only the input mode for the final command.

```sh
surfink fit reader-raw --train cache-A A/inklabels.png --train cache-B B/inklabels.png --mode raw
surfink predict cache-C reader-raw result-raw --mode raw
surfink predict cache-C reader-raw result-transfer --mode local --transfer
```

Generate full-field side-by-side images and scores locally. The last column is optional optical evidence. It is visually separate and never enters inference. Repeat for all test specimens, including F6.

```sh
surfink compare cache-C result-raw result-local pair.png --labels C/inklabels.png
surfink compare cache-C result-raw result-transfer transfer.png --labels C/inklabels.png
surfink score cache-C C/inklabels.png result-local --before result-raw
surfink score cache-C C/inklabels.png result-transfer --before result-raw
```

A different experiment is to train `--mode mixed`, and then run this one reader on `raw` and `local`. Its weights are fixed during both predictions but its training included corrected inputs. The two experiments have different interpretations.

## Check the numerical results

Compare the first four per-fragment rows against [primary.csv](../tables/primary.csv). The mean is the arithmetic mean of F3 and F4 metrics. A different number of eligible or positive pixels indicates a different label, mask, grid, threshold or scan. Fix the input discrepancy before comparing models.

`quick --check` also yields held-out edge errors. Score its two-layer CT contrast maps directly with `surfink score preview C/inklabels.png preview/local.npy --before preview/raw.npy`. These contrasts have no learned weights. [The evidence guide](EVIDENCE.md) identifies additional historical controls that require materials outside this package.

The reported split is fixed. A new user who has already seen these results can reproduce the computation, but this does not create a fresh blind evaluation.
