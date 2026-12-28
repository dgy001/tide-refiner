# First · Reversible surface repair for VC3D

A surface editor can make a useful correction at one fold and introduce a crossing at another. **First** keeps the original, fits a candidate inside a user-defined edit mask, and shows what survived. Inspect both surfaces in VC3D before importing the candidate. You can withdraw an unchanged candidate or redo it under a new ID.

First is a separate local panel for VC3D Agent Bridge v2. It works on existing, registered TIFXYZ grids with the same material addresses. It needs no TIDE refit, cloud account, trained weights or scroll data to run the synthetic example.

**[Run the source](#run-the-source) · [Try an edit](#try-an-edit) · [Evidence and limitations](RESULTS.md)**

## What the solver does

For a proposed displacement field, the solver considers a joint edit and a repair-first sequence. It checks the saved endpoint on the native triangulation and records changes to crossing pairs by identity. The preview lets you inspect reductions, rejected changes and additional movements before committing a copy. A positive geometric result cannot establish that a vertex sits on the intended winding. Compare against CT and the adjacent sheets.

In a retrospective study of 72 proposed edits on PHercMANBp and PHerc0172, 8 proposals introduced crossings. On those 8, First preserved **37,195 of 39,611** requested vertex changes exactly, with **zero newly introduced transverse pairs**. There were still 3,454 old pairs. The prior joint solver retained 366 more requested moves and removed three fewer old pairs. [See the controls, point-edit tradeoffs and a counterexample.](RESULTS.md)

## Run the source

Tested on Linux x86-64 with CPython 3.12, Tk, a C11 compiler and a C++17 compiler with signed 128-bit integers. Use a local filesystem with room for compilation and the solver's 12.25 GiB free-space reserve. The source tree uses LF line endings. The desktop requires a compatible VC3D executable. The smoke test uses a new, disposable project and two private application processes. No existing project is opened.

Run the following in this directory in a fresh checkout. It prepares a private Python environment and checks out the compatible bridge client. The client keeps its upstream license. VC3D itself is external.

```sh
set -eu
root="$PWD"
job="$(mktemp -d)"
python3.12 -m venv "$job/env"
py="$job/env/bin/python"
"$py" -m pip install --only-binary=:all: --require-hashes -r vc3d-sentry/requirements.lock
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git "$job/villa"
git -C "$job/villa" checkout 9adb258d71716921549a73e20a0c6a15cc195cf9 -- volume-cartographer/tools/vc3d-mcp
ln -s "$job/villa/volume-cartographer/tools/vc3d-mcp" "$root/vc3d-mcp"
"$py" -B make_packet.py
packet="$root/Sentry-First-0.4-runtime.zip"
cd "$root/vc3d-sentry"
"$py" -B -m unittest discover -s tests -p 'test_*.py'
```

The script rebuilds a deterministic solver archive from the included text sources, checks it against the panel's digest and refuses an unexpected archive. The archive SHA-256 is `ea139ccdb513506a1515b45f7382a8b44f4c24f98e47fe1748e00edd63b479ba`.

For the portable optimizer, obtain the unmodified [SciPy 1.18.1 source distribution](https://pypi.org/project/scipy/1.18.1/#files). The following command fetches it from PyPI. The extractor verifies both the archive and each required file including its license. Continue in the same shell.

```sh
"$py" - "$job/scipy-1.18.1.tar.gz" <<'PY'
import json, shutil, sys, urllib.request
with urllib.request.urlopen("https://pypi.org/pypi/scipy/1.18.1/json") as stream:
    meta = json.load(stream)
url, = [f["url"] for f in meta["urls"] if f["filename"] == "scipy-1.18.1.tar.gz"]
with urllib.request.urlopen(url) as stream, open(sys.argv[1], "xb") as out:
    shutil.copyfileobj(stream, out)
PY
export SENTRY_LBFGSB="$job/lbfgsb"
"$py" -B numerics/source.py "$job/scipy-1.18.1.tar.gz" "$SENTRY_LBFGSB"
"$py" -B tests/canary.py "$job/bent-strip" "$packet" "$job/cache"
```

The bent strip uses generated coordinates. The expected result removes 19 crossing pairs and adds zero. To exercise the full bridge, set `vc3d` to a local VC3D executable or AppImage built with Agent Bridge v2, project stores and object import/export. The reference revision is the villa commit above. Use new working directories each time.

```sh
vc3d=/absolute/path/to/VC3D.AppImage
"$py" -B tests/selftest.py "$job/restart" --vc3d "$vc3d" --packet "$packet" --cache "$job/cache"
```

Expect `PASS` and coordinate digest `c528c363e0267780049219cb1c17d3061fc77806bc3b2a31fd122e9b02cc4000` after preview, import, verification, undo, redo and restart. The record is in `$job/restart/verified.json`. Stop on a mismatch and keep the solver log.

## Try an edit

Use a **copy** of a project and only one writer. Start VC3D with a private local bridge. In a second shell or from the same terminal after backgrounding VC3D, give the panel that same socket. Keep the bridge local, as it can control your project.

```sh
sock="$job/first.sock"
"$vc3d" --agent-bridge-name "$sock" &
# Open your project copy in VC3D and wait for its surfaces to load.
"$py" -B panel.py --socket "$sock" --packet "$packet" --workspace "$job/reviews" --cache "$job/cache"
```

1. Select the original and a corresponding proposal, or choose **Edit a copy**, make a small native edit, then **Save edit**. For an existing fold, **Repair within permission** lets you draw the editable region.
2. Select **first** and **portable**, then **Preview**. Check all remaining pairs, including groups outside the editable region. A separated group is different from a clear chart. Review extra moves and lock any that should stay fixed.
3. Use the map and **Go to candidate** to examine the corresponding sheet in CT. Inspect uncertain areas and holes manually. Reject the proposal if it moves to another winding.
4. **Add candidate** imports a new surface and checks its saved coordinates and mask. **Undo repair** retires that unchanged candidate. **Redo repair** creates a fresh ID. These actions have their own history, independent of VC3D's native edit undo. After any later edit, refresh and create a fresh preview before interpreting old counts.

This source edition is for the First merge and SnapHook point path. The latter needs your own registered binary M7 guide. The separate historical Joint packet, standalone installers, experimental learned point methods and their weights are omitted. Launch the panel as shown above. The source is provided for research use and inspection. Validate unfamiliar grids on copies.

## Credits and scope

Original contributions use the [MIT license](LICENSE). Substantial work on implementation, tests and analysis used AI assistance. [ScrollPrize/villa](https://github.com/ScrollPrize/villa) supplies VC3D, the bridge and TIFXYZ format. We retain the MIT notices for [Erwin Nieuwlaar's SnapMeshes](solver/SnapMeshes/LICENSE) and [Josep Carreras's windcheck](solver/windcheck/LICENSE) in the source tree. See their [SnapMeshes source](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/mesh/snap_meshes.py) and [windcheck source](https://github.com/joe-carr-data/windcheck/tree/2b0fb2f3d305d3727dcb24a8eaa73c3c8ce5c3ce). The solver and interpretation here are our own. No endorsement is implied.

The underlying CT and segmentation work is credited to Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, the segmentation and annotation teams, and the [M7 surface model](https://huggingface.co/scrollprize/surface_m7_nnunet). See the [official data and terms](https://scrollprize.org/data). This release contains software and aggregate measurements only. Data access and redistribution are governed separately.
