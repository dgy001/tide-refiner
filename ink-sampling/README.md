# Surface Ink

**Correct the sampling depth and train the ink detector on the corrected profiles.** Surface Ink keeps the supplied UV grid fixed. It estimates a displacement along each existing surface normal and extracts CT texture at the new depth. It can render contrast without weights or train a CPU reader to produce dense ink scores.

The input is an existing surface volume. Use this tool after segmentation. It cannot find sheets in an unsegmented scan. It does not generate characters or infer what a text should say.

## What changed on real fragments?

Two P.Herc. Paris 2 fragments supplied training data. On the prespecified pair from P.Herc. Paris 1, mean average precision against optical tracings rose from **0.271 to 0.380** with matched training. At a 5% background false positive rate, mean recall rose from **20.2% to 31.2%**. These results measure localization of known surface ink. No characters were transcribed or counted.

| Held out exposed fragment | Raw AP | Local AP | Matched change | Raw reader kept fixed, change |
|---|---:|---:|---:|---:|
| F3 · P.Herc. Paris 1 fr. 34 | .332 | .404 | +.071 | −.174 |
| F4 · P.Herc. Paris 1 fr. 39 | .209 | .357 | +.148 | −.076 |
| F5 · P.Herc. 1667 Cr. 1 fr. 3 | .156 | .260 | +.103 | +.073 |
| F6 · P.Herc. 51 Cr. 4 fr. 8 | .345 | .342 | −.003 | −.106 |

The last column is a post hoc diagnostic. Only the input changed. The reader had never seen the corrected profiles in training. **Keep the detector and its sampling method together.** A separate frozen reader trained on mixed inputs gained on the primary pair. F6 had a smaller CT edge error and a small negative change in the primary ink comparison. The published ink-ID displays remain strong references. This work does not establish a win over them.

[Read the comparisons and limitations](docs/EVIDENCE.md) · [Replicate the experiment](docs/REPLICATION.md) · [Use the files in another pipeline](docs/FORMATS.md)

## Try your own surface

Use Python 3.10 or later. Run from the source directory. The base install needs NumPy, OpenCV and tifffile. The reader extra adds PyTorch. A local Zarr array or group also needs the zarr extra. Install a CPU build of PyTorch appropriate to your platform if required. The commands below use illustrative local names. All research data and model weights must be supplied or generated locally.

```sh
python -m pip install ".[reader,zarr]"
python -m surfink --help
python -m unittest discover -s tests -v
```

A first look needs no learned weights or ink labels. Use 65 numbered TIFF layers from 00 to 64, a ZYX NPY file or a local Zarr array. Layer 32 is the original surface. The direction of increasing layer index must point towards the low-intensity, exposed side.

```sh
surfink quick fragment/surface_volume preview --mask fragment/mask.png --check
```

Read `preview/comparison.png` from left to right as the original center, a fixed −3 layer shift, local correction and an air-side fit. These are CT contrast maps. Dark features can be fibers, damage or noise. The optional check measures a held-out CT edge proxy. The `*_dz.tif` files are continuous displacements in layer units on a four-pixel grid.

## Train and read

```sh
surfink prepare A/surface_volume cache-A --mask A/mask.png
surfink prepare B/surface_volume cache-B --mask B/mask.png
surfink prepare C/surface_volume cache-C --mask C/mask.png
surfink fit reader-local --train cache-A A/inklabels.png --train cache-B B/inklabels.png --mode local
surfink predict cache-C reader-local result-local --mode local
```

Open `result-local/ink.png`. Darker pixels indicate stronger CT responses. Use the signed `score.npy` logits for analysis. The model never needs an optical image of C for prediction. The example assumes the training and target surfaces are disjoint.

To see which marks the correction recovered or lost, train a reference model with `--mode raw` on the same training set and run it with `--mode raw`. [The replication guide](docs/REPLICATION.md) includes both commands, fixed-weight controls and an automated multi-fragment run.

## Scope and rights

This source distribution provides original software, documentation, numerical tests and aggregate results. It contains no scans, input masks, ink maps, images, mesh data, pretrained weights, transcriptions or third-party source. Tests generate small mathematical fixtures locally for software checks only. The program has no downloader, telemetry, publishing or submission step.

The MIT license covers this original contribution. Rights to data, scientific publications, input models and outputs derived from them remain separate. Obtain authorized inputs independently and follow their terms, including any restrictions on publication. Public availability by itself does not grant redistribution rights.

Data used in the preparation of this article were obtained from the **EduceLab-Scrolls** dataset, © EduceLab / University of Kentucky. S. Parsons, C. S. Parker, C. Chapman, M. Hayashida and W. B. Seales (2023), *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT*, [doi 10.48550/arXiv.2304.02084](https://doi.org/10.48550/arXiv.2304.02084). The [Vesuvius Challenge data portal](https://scrollprize.org/data) provides current access information.

This implementation and the experiments used substantial AI assistance. [Contribution overview](docs/CONTRIBUTION.md) · [Technical evidence](docs/EVIDENCE.md) · [Aggregate transfer results](tables/transfer.csv)
