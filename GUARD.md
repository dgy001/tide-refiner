# Check a saved edit before rendering in VC3D

[Download Guard 0.5.0rc2](https://github.com/dgy001/tide-refiner/raw/refs/heads/main/TIDE-Guard-0.5.0rc2.zip) · [Checksum](README.md#source-integrity) · [Report a trial](#share-a-trial)

Give Guard two TIFXYZ folders. It writes a third, reducing edits that introduce contacts or violate shape limits. Check the full grid before merging. A crop can miss distant folds.

**Use the normalized surface before refitting as `original`.** The saved edit is `draft`. In the 0.4 PHercParis4 example these are `input.tifxyz` and `tide.tifxyz`. A copy of the edit used as the reference would hide new crossings.

## Run on your files

Activate your 0.4 Python environment with NumPy and tifffile. In Bash or zsh, start beside the ZIP in a writable local folder outside both inputs. Guard compiles locally with C++17 and runs offline without CT or predictions. The default disk reserve for a small trial is 12.125 GiB, plus room for its output.

Replace the two paths with **absolute paths**. Keep the inputs unchanged. Each run gets a fresh folder and a unique output name.

```sh
original='/path/to/normalized.tifxyz'
draft='/path/to/edited.tifxyz'
(
  set -e
  if [ "$original" -ef "$draft" ]; then echo 'Choose two different input folders.'; exit 1; fi
  job=$(mktemp -d "$PWD/guard.XXXXXX")
  out="$job/${job##*/}.tifxyz"
  printf 'Run folder  %s\n' "$job"
  python3 -B -m zipfile -e TIDE-Guard-0.5.0rc2.zip "$job"
  cd "$job/TIDE-Guard-0.5.0rc2"
  python3 -B -m tide_guard05 doctor
  python3 -B -m tide_guard05 check "$original" "$draft"
  python3 -B -m tide_guard05 run "$original" "$draft" "$job/work" "$out" --review
  python3 -B -m tide_guard05 verify "$job/work" "$out"
  printf 'Open in VC3D  %s\n' "$out"
)
```

Wait for `Open in VC3D`. `check` validates the files. Confirm matching UV addresses, origin and voxel size yourself. `run` checks the saved geometry. `verify` compares files with the local receipt.

## Read the result

In the run folder, filter both CSVs to `kind=transverse`, `mesh=native`, `scope=any`. These rows count crossings on complete quads split from upper right to lower left.

| File | Compare against the original |
|---|---|
| `work/delta/change.csv` | The draft you supplied |
| `work/comparison/change.csv` | The guarded output |

`edited` is the total in that surface. It equals `original − removed + new`. **Zero new pairs can coexist with many remaining crossings.** The `mesh=all` rows include mixed diagonal choices and partial cells. Rows overlap, so do not add them.

1. In a copy of your VC3D project, load the printed TIFXYZ as a separate surface. Switch between all three surfaces at the same volume level, XY slice, zoom and contrast.
2. If `work/residual-returned/queue.csv` exists, start with the first row. Locate the midpoint `x,y,z` in the input voxel frame. Check the nearest XY slice and its neighbors. Compare the fiber texture for both material locations `row,col` and `other_row,other_col`. Each zero-based pair locates a cell’s upper-left vertex.
3. Compare `contact_vox` with `previous_vox`, the new and original intersection lengths in voxels. An existing segment can grow. The queue samples residual native crossings by region. A pair can appear twice. With no residual native crossings there is no queue.

If a trace jumps sheets or the fibers look worse, keep the original. The check cannot certify winding identity or a collision-free path. Rerun after resampling or merging.

## If it stops

- **Setup.** See the extracted README for a fresh Python 3.12 or 3.13 environment. Set `CXX` to a C++17 compiler supporting signed 128-bit integers.
- **Input rejected.** Match grid size, `meta.json` scale and −1 holes. Use uncompressed contiguous float32 `x.tif`, `y.tif` and `z.tif` with no external mask. Preserve precision. See the extracted README for coordinate limits.
- **Resources.** If the free-space check fails, use a roomier local disk. A site-specific reserve in GiB can be set with `TIDE05_RESERVE_GIB`. Wait for memory pressure to clear. Ignore intermediate files in `pending`.

## Share a trial

[Open a public issue draft](https://github.com/dgy001/tide-refiner/issues/new?title=Guard%200.5.0rc2%20trial&body=Guard%200.5.0rc2%20trial%0A%0AOS%20and%20CPU%20family%0APython%20and%20compiler%20versions%0AInput%20type%20%28synthetic%2C%20paired%20crop%20or%20full%20grid%29%0ALast%20step%20reached%20%28check%2C%20run%2C%20verify%20or%20VC3D%29%0AChoice%20%28original%2C%20draft%2C%20guarded%2C%20none%20or%20undecided%29%0AReason%20in%20general%20terms%20%28alignment%2C%20fold%2C%20speed%20or%20compatibility%29%0A%0AKeep%20this%20public%20report%20text-only.%20Omit%20paths%2C%20coordinates%2C%20IDs%2C%20logs%2C%20screenshots%2C%20datasets%20and%20text%20from%20scans.) only if you wish to share feedback. Review the draft before posting. If Issues is unavailable, keep the same notes locally.

Record your platform, tool versions, input type, last successful step and which surface you would keep and why. **Leave out paths, coordinates, IDs, raw logs, screenshots, data and any text seen in scans.**
