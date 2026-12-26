# Software and upstream work

All code paths below are relative to the extracted [source kit](TIDE-0.4-Software.zip).

The [MIT license](LICENSE) covers original software. The included external code retains its own MIT terms in SnapMeshes (`third_party/SnapMeshes/LICENSE`) and windcheck (`third_party/windcheck/LICENSE`). The demo spiral is generated analytically. No endorsement is implied.

## Optional PHercParis4 inputs

Review the [source conditions](https://scrollprize.org/data_browser/PHercParis4) and any applicable [Data Agreement](https://forms.gle/HV1J6dJbmCB2z5QL8). The 2026 scan has additional publication conditions through 25 June 2027. Respect the stated release conditions thereafter. Technical experimentation is allowed under the source terms. Do not redistribute restricted materials or disclose hidden text. Running a script does not grant data rights.

The reader (`paris4.py`) gives exact URLs and input checksums for the Gen19 normalized mesh and uses the registered recto prediction and optional CT. Local outputs include cropped and refitted surfaces, sampled profiles, and optionally resampled, contrast-adjusted CT with triangle overlays. Data and derivatives remain subject to the source terms. Preserve attribution and check permissions before any onward sharing. No raw or derived scroll data are included here.

- Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. [Data and citation](https://scrollprize.org/data) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the segmentation and annotation teams as well. The same data terms apply to derivatives here.
- PHercParis4 [scan browser](https://scrollprize.org/data_browser/PHercParis4) · generation 19 by Sean and the Vesuvius Challenge team. [Fit notes, including inputs](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit/FIT_NOTES.md) · [TIFXYZ chart metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20260926044226-spiral-output-generation-19/mesh/intermediate/tifxyz_normalized/meta.json). XYZ coordinates are in 9.6 µm voxels. PS2 in this release is our shorthand for the public 2 µm recto prediction (ps256, threshold 0.45), array 2.
- [Erwin Nieuwlaar, PHerc343 First Letters](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/mesh/snap_meshes.py) (MIT) for the upstream snap control, the exact source under third_party/SnapMeshes, and its adapted CPU implementation. The Python file documents the original method. The trial runs without the Zarr Python API.
- [Josep Carreras, windcheck](https://github.com/joe-carr-data/windcheck/tree/2b0fb2f3d305d3727dcb24a8eaa73c3c8ce5c3ce) (MIT) for the independent self-intersection engine under third_party/windcheck. Do not confuse our correction algorithm with their repair policies, reference derivatives or benchmark. No claim of windcheck certification.
- [ScrollPrize/villa](https://github.com/ScrollPrize/villa) for VC3D, the TIFXYZ convention. No application binary distributed.

[Spiral fitting by Henderson and collaborators](https://github.com/pmh47/spiral-fitting) is upstream. Software, experiments and documentation used substantial AI assistance.
