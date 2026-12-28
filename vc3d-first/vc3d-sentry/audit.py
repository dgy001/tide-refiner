"""Verify endpoint reports against their saved geometry and prepare an importable copy."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import numpy as np

import sections

from backend import FIRST, use_pillow
from session import require

if use_pillow():
    import planes as tifffile
else:
    import tifffile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def geometry(path):
    meta = read(path / "meta.json")
    require(meta["format"] == "tifxyz" and np.shape(meta["scale"]) == (2,) and
            np.allclose(meta["scale"], [.05, .05], atol=1e-6, rtol=0),
            "Sentry requires TIFXYZ with 20 voxel pitch.")
    for child in path.iterdir():
        require(child.is_file() and not child.is_symlink(), "Unsafe surface file")
    planes = [tifffile.imread(path / f"{k}.tif") for k in "xyz"]
    require(all(a.ndim == 2 and a.dtype == np.float32 and a.shape == planes[0].shape
                and min(a.shape) > 1 and a.size <= 1_000_000 and np.isfinite(a).all() for a in planes),
            "Expected aligned finite float32 XYZ planes up to one million addresses.")
    xyz = np.stack(planes, axis=-1)
    valid = (xyz >= 0).all(axis=2)
    require((xyz[~valid] == -1).all(), "Ambiguous invalid XYZ samples.")
    if (path / "mask.tif").exists():
        mask = tifffile.imread(path / "mask.tif")
        h, w = valid.shape
        require(mask.ndim == 2 and mask.dtype.kind in "bui" and
                mask.shape[0] % h == mask.shape[1] % w == 0, "Misaligned validity mask")
        valid &= (mask > 0).reshape(h, mask.shape[0] // h, w, mask.shape[1] // w).all((1, 3))
    require(valid.any() and xyz[valid].max() < 100000, "Empty or out-of-range surface")
    xyz[~valid] = -1
    return meta, xyz


def check_copy(source, target):
    a, x = geometry(source)
    b, y = geometry(target)
    for key in ("uuid", "coordinates", "coordinate_binding", "scale"):
        require(a.get(key) == b.get(key), f"Changed {key} on export")
    require(x.shape == y.shape and digest(x) == digest(y), "Grid changed on export")
    for channel in ("x", "y", "z", "mask"):
        before, after = (p / f"{channel}.tif" for p in (source, target))
        require(before.exists() == after.exists(), f"Missing or added {channel} plane")
        if before.exists():
            left, right = tifffile.imread(before), tifffile.imread(after)
            require(left.dtype == right.dtype and left.shape == right.shape and
                    digest(left) == digest(right), f"Changed raw {channel} plane")
    return digest(y)


def review_items(output, components=None):
    def rows(name):
        file = output / name
        if file.exists():
            with file.open(newline="") as stream:
                yield from csv.DictReader(stream)

    items = []
    scored = set()
    ids = set()
    for row in rows("groups.csv" if (output / "groups.csv").exists() else "regions.csv"):
        if row["kind"] != "native":
            continue
        scored.add((int(row["sample_row"]), int(row["sample_column"])))
        ids.add(int(row["id"]))
        status = "separated" if int(row["separated"]) else (
            "low margin" if int(row["cleared"]) else "remaining")
        items.append(dict(label=f"Group {row['id']} · {status} · {row['remaining']}/{row['count']}",
                          row=int(row["sample_row"]), col=int(row["sample_column"])))

    # Group scores cover only components touching the editable mask. The exact
    # contact list covers the whole chart. Keep the solver IDs and margins.
    if components is None:
        components = sections.groups(output / "contacts.csv")
    number = 0
    for (r, c), events in sorted(components.items()):
        if (r, c) in scored:
            continue
        while number in ids:
            number += 1
        left = sum(state == "remains" for state, _ in events)
        items.append(dict(label=f"Group {number} · unscored · {left}/{len(events)}", row=r, col=c))
        number += 1

    def distance(row):
        return float(row.get("distance", row.get("displacement")))

    extra = sorted(rows("additional.csv"), key=lambda r: -distance(r))
    for row in extra:
        items.append(dict(label=f"Extra move · {distance(row):.2f} vox",
                          row=int(row["row"]), col=int(row["column"])))
    for row in rows("inspect.csv"):
        items.append(dict(label=f"Proposal difference · {float(row['distance_to_proposal']):.2f} vox",
                          row=int(row["row"]), col=int(row["column"])))
    if (output / "motion.tif").exists():
        report = read(output / "report.json")
        r, c = report["hint"]
        items.append(dict(label="Mark hint", row=r, col=c))
        distance_map = tifffile.imread(output / "motion.tif")
        moved = np.flatnonzero(distance_map)
        for i in moved[np.argsort(-distance_map.flat[moved], kind="stable")]:
            r, c = np.unravel_index(i, distance_map.shape)
            items.append(dict(label=f"Point fit · {distance_map[r, c]:.2f} vox", row=int(r), col=int(c)))
    return items


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(root):
    hashes = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Symbolic link in review")
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = sha(path)
    return hashes


def seal(path, data):
    write(path, data)
    write(path.with_suffix(".sha256"), sha(path))


def sealed(path):
    require(sha(path) == read(path.with_suffix(".sha256")), f"Changed receipt {path.name}")
    return read(path)


def materialize(src, dst, name, result=None, source=None):
    """Retain the input mask, frame and masked-out XYZ, including sub-grid masks."""
    meta, x = geometry(src)
    other = set(p.name for p in src.iterdir()) - {"meta.json", "mask.tif", "x.tif", "y.tif", "z.tif"}
    require(not other, f"Additional channels need manual review: {sorted(other)}")
    dst.mkdir(mode=0o700)
    id_ = str(uuid.uuid4())
    updated = {k: meta[k] for k in ("format", "type", "coordinates", "coordinate_binding",
                                     "scale", "tiff_dimensions") if k in meta}
    updated.update(uuid=id_, name=f"{name} {id_[:8]}", source=source or "VC3D edit copy")
    valid = x[..., 0] >= 0
    z = x if result is None else result
    require(x.shape == z.shape and np.array_equal(valid, z[..., 0] >= 0), "Changed material support")
    updated["bbox"] = [z[valid].min(0).tolist(), z[valid].max(0).tolist()]
    write(dst / "meta.json", updated)
    if (src / "mask.tif").exists():
        shutil.copyfile(src / "mask.tif", dst / "mask.tif")
    for index, axis in enumerate("xyz"):
        plane = tifffile.imread(src / f"{axis}.tif")
        plane[valid] = z[..., index][valid]
        tifffile.imwrite(dst / f"{axis}.tif", plane, metadata=None)
    require(digest(geometry(dst)[1]) == digest(z), "Staging changed the repair.")
    return updated


def permission(root, x, y, mark):
    path = root / "permission.tif"
    valid = x[..., 0] >= 0
    if mark:
        r, c = mark["cell"]
        rows, cols = np.ogrid[:valid.shape[0], :valid.shape[1]]
        scope = valid & (abs(rows - r) <= 20) & (abs(cols - c) <= 20)
    else:
        scope = valid if path.exists() else (x != y).any(2)
    if path.exists():
        mask = tifffile.imread(path)
        require(mask.shape == valid.shape and mask.dtype.kind in "bui",
                "Expected an integer TIFF with one pixel per material vertex.")
        scope &= mask > 0
    if not mark:
        require(digest(x[~scope]) == digest(y[~scope]),
                "The proposal changes vertices outside the editable mask.")
    return scope


def trouble(details):
    """Apply the 0.3 strict gates as well as First's endpoint checks."""
    issues = []
    def zero(section, keys, label):
        for key in keys.split():
            if section[key] != 0:
                issues.append(f"{label}.{key} = {section[key]}")

    zero(details["active"], "denied new_same new_mixed deeper closer hidden cutoffs", "active")
    shape = details["shape"]
    zero(shape, "flip cut45 cut60", "shape")
    if not (shape["min_cos"] >= .519999 and shape["min_projected"] >= .319999 and
            shape["max_area"] <= 1.900001 and shape["strain"] <= .240001):
        issues.append("Distortion outside Sentry limits")
    for name in ("same", "mixed", "native"):
        zero(details["uncapped"][name], "added deeper near_added false_new ambiguous disagreement", name)
    for name in ("all", "native"):
        zero(details["adjacent"][name], "added deeper", f"adjacent.{name}")
    return issues


def contacts(audit):
    result = {}
    for kind in ("interior", "overlay", "touch", "zero"):
        result[kind] = {label: audit[f"exact_{kind}_{field}"] for label, field in
                        zip(("before", "after", "new", "removed"), ("old", "now", "added", "removed"))}
        row = result[kind]
        require(all(type(v) is int and v >= 0 for v in row.values()) and
                row["before"] - row["removed"] + row["new"] == row["after"],
                "Invalid exact contact report")
    return result


def binary_pages(volume, pages):
    """Reject incomplete or multi-level image data even if the mark happened to improve."""
    import numcodecs

    layout = read(volume / ".zarray")
    codec = layout.get("compressor")
    require(not codec or codec.get("id") in ("blosc", "zstd", "gzip", "zlib"), "Unsupported M7 codec")
    decode = numcodecs.get_codec(codec).decode if codec else bytes
    length = int(np.prod(layout["chunks"]))
    occupied, issues = set(), []
    for page, expected in pages.items():
        path = (volume / page).resolve()
        require(path.is_relative_to(volume), "Invalid M7 page")
        payload = path.read_bytes() if expected and path.is_file() else None
        if not payload or hashlib.sha256(payload).hexdigest() != expected:
            issues.append(f"Missing or changed M7 page {page}")
            continue
        pixels = np.frombuffer(decode(payload), dtype="u1")
        require(pixels.size == length, "Wrong M7 page length")
        high = int(pixels.max())
        if high:
            occupied.add(high)
        if len(occupied) > 1 or ((pixels != 0) & (pixels != high)).any():
            issues.append("Non-binary volume. Use a thresholded surface response, never CT.")
            break
    if not occupied:
        issues.append("No M7 response in the sampled pages")
    return issues


def mark_issues(report, mark, x, z):
    require(report["mode"] == "SnapHook" and report["xyz"] == mark["xyz"]
            and report["hint"] == mark["cell"], "Mark or row/column mismatch.")
    issues = []
    if not report["stable_projection"] or not report["after"] < report["before"]:
        issues.append("No stable improvement at the mark")
    if report["guard"]["denied"] or report["after"] > 5:
        issues.append("Rejected point fit")
    if report["changed"] != int((x != z).any(2).sum()):
        raise ValueError("Point movement count mismatch")
    pages = report["profile_source"]["pages"]
    require(report["profile_source"]["precomputed_guide"] and pages, "No registered guide or profiles.")
    volume = Path(mark["m7"])
    if "ct" in mark and sha(Path(mark["ct"]["path"])) != mark["ct"]["sha256"]:
        issues.append("The registered CT frame changed")
    if sha(volume / ".zarray") != mark["layout"] or sha(volume.parent / "meta.json") != mark["frame"]:
        issues.append("The M7 layout changed")
    else:
        issues += binary_pages(volume, pages)
    return issues


def cap_issues(changes, limit):
    if limit is None:
        return []
    require(type(limit) in (int, float) and np.isfinite(limit) and limit >= 0 and "max_extra" in changes,
            "The extra-movement limit requires a merge and a non-negative distance.")
    if changes["max_extra"] > limit:
        return [f"Extra move exceeds {limit:g} vox. Lock extras again or revise permission."]
    return []


def inspect(root, archive_hash, mode, mark, max_extra_limit=None):
    out = root / "audit"
    report = read(out / "report.json")
    left, x = geometry(root / "original")
    right, y = geometry(root / "proposal")
    require(x.shape == y.shape and np.array_equal(x[..., 0] >= 0, y[..., 0] >= 0),
            "Proposal support changed.")
    scope = permission(root, x, y, mark)
    first = archive_hash == FIRST
    path = out / ("candidate.tifxyz" if first else "accepted.tifxyz")
    _, z = geometry(path)
    require(z.shape == x.shape and np.array_equal(z[..., 0] >= 0, x[..., 0] >= 0),
            "Candidate material support changed.")
    issues = []
    if first:
        manifest = files(out)
        del manifest["digests.json"]
        require(manifest == read(out / "digests.json"), "First output differs from digests.json.")
        require((report["input"], report["guide"], report["output"]) ==
                (digest(x), digest(y), digest(z)), "First report does not match geometry.")
        pairs = contacts(report if mark else report["audit"])
        if report["review_required"] is not False:
            issues.append("First requires manual review")
        if mark:
            issues += mark_issues(report, mark, x, z)
            endpoint = read(root / "endpoint.json")
            require(endpoint["input"] == digest(x) and endpoint["output"] == digest(z)
                    and contacts(endpoint["exact"]) == pairs, "Point fit audit disagreement")
            issues += trouble(endpoint["details"])
            details = None
            motion = tifffile.imread(out / "motion.tif")
            require(np.array_equal(motion, np.linalg.norm(z.astype(float) - x, axis=2).astype("f4")),
                    "Changed motion map")
            changes = dict(changed=report["changed"], peak=report["peak"], before=report["before"],
                           after=report["after"])
        else:
            require(mode == "first" and report["mode"] == "First", "Wrong solver mode.")
            changes = report["movement"]
            details = report["details"]
    else:
        proof = read(out / "exact.json")
        require(report["mode"] == mode and digest(x) == proof["before"] == report["input"]["sha"]
                and digest(y) == report["proposal"]["sha"] and
                digest(z) == proof["after"] == report["output"]["sha"], "Joint report mismatch.")
        pairs = {k: proof[k] for k in ("interior", "touch", "overlay")}
        changes = report["changes"]
        details = report["accepted"]
    for kind, entry in pairs.items():
        if entry["new"]:
            issues.append(f"Added {kind} contacts")
    groups = None
    if details is not None:
        issues += trouble(details)
        groups = next(item for item in details["clusters"] if item["kind"] == "native")
        require(report["editable"] == digest(scope) and
                np.array_equal(tifffile.imread(out / "editable.tif") > 0, scope),
                "Solver permission differs from the reviewed mask.")
        extra = (y == x).all(2) & (z != x).any(2)
        require(changes["unrequested"] == int(extra.sum()) and
                np.array_equal(tifffile.imread(out / "additional.tif") > 0, extra),
                "Extra movement map mismatch")
        changes = dict(changes, max_extra=float(np.max(np.linalg.norm(
            z[extra].astype(float) - x[extra], axis=1), initial=0.)))
    issues += cap_issues(changes, max_extra_limit)
    if digest(x[~scope]) != digest(z[~scope]):
        issues.append("Candidate moves vertices outside the editable mask")
    if np.array_equal(x, z):
        issues.append("No accepted movement")
    summary = dict(sha=digest(z), inputs=[digest(x), digest(y)], contacts=pairs,
                   exact=pairs["interior"], changes=changes, groups=groups, scope=digest(scope),
                   blockers=issues, choice=report.get("choice"), moved=int((x != z).any(2).sum()))
    return summary, z


def inventory(root):
    result = {k: files(root / k) for k in ("original", "proposal", "audit", "candidate.tifxyz")}
    for name in ("permission.tif", "worker.json", "endpoint.json"):
        if (root / name).is_file():
            result[name] = sha(root / name)
    return result


def checked(root, approve=False):
    data = sealed(root / "preview.json")
    require(data["schema"] == 2 and inventory(root) == data["files"],
            "Review files changed. Make a new preview.")
    if approve:
        summary, _ = inspect(root, data["release"], data["mode"], data["mark"], data.get("max_extra_limit"))
        require(not summary["blockers"], "Review only. " + ", ".join(summary["blockers"]))
        require(all(data[k] == v for k, v in summary.items()), "Review report changed")
        require(not (root / "discarded.json").exists(), "This preview was discarded.")
    return data


def restrict_extras(root, dest, *, cell=None, over=None):
    """Remove permission at previous extra moves. Always re-solve the entire registered chart."""
    data = checked(root)
    require(data["mode"] in ("first", "joint", "repair") and (root / "permission.tif").exists(),
            "Choose a masked merge or local repair.")
    require((cell is None) != (over is None), "Select one extra vertex or a movement threshold.")
    x, y, z = [geometry(root / k)[1] for k in ("original", "proposal", "candidate.tifxyz")]
    scope = permission(root, x, y, None)
    require(digest(scope) == data["scope"], "Permission changed after review.")
    extra = (x == y).all(2) & (z != x).any(2) & scope
    if cell is not None:
        require(len(cell) == 2 and all(0 <= k < n for k, n in zip(cell, scope.shape)) and extra[tuple(cell)],
                "Select a vertex labelled Extra move.")
        extra = np.zeros_like(scope)
        extra[tuple(cell)] = True
    else:
        require(np.isfinite(over) and over >= 0, "Choose a finite, non-negative threshold.")
        extra &= np.linalg.norm(z.astype(float) - x, axis=2) > over
    reduced = scope & ~extra
    require(extra.any(), "No extra moves in this selection")
    require(reduced.any(), "No editable vertices left")
    require(np.array_equal(x[~reduced], y[~reduced]), "A proposed change would be excluded.")
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with dest.open("x+b") as stream:
        tifffile.imwrite(stream, reduced.astype("u1") * 255, metadata=None)
    return dict(path=str(dest), snapshot=data["sources"]["original"], prior=data["sha"],
                held=int(extra.sum()), remaining=int(reduced.sum()), scope=digest(reduced))
