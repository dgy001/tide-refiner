"""VC3D surface repair, with registered snapshots, preview and reversible application."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import tempfile
from threading import Event

import numpy as np

import backend
import editing
import lifecycle
from audit import (check_copy, checked, digest as digest, geometry, inspect, inventory, materialize,
                   permission, read, restrict_extras, review_items, seal, sealed, sha, tifffile as tifffile, write as write)
from session import Session, require
import sections


async def focus_mark(vc, original, proposal):
    """Read one user-controlled linked slice position. Never infer a winding from XYZ."""
    state = await vc.call("state.get")
    context = vc.frame(state)
    uid = (state.get("activeSurface") or {}).get("id")
    require(uid and uid in (original, proposal), "Activate the original or the guide in VC3D first.")
    point = (state.get("focusPoi") or {}).get("position")
    require(point and all(k in point for k in "xyz"), "Set the VC3D focus on the intended sheet.")
    return dict(xyz=[point[k] for k in "xyz"], frame=context)


def registered_guide(meta, context):
    """Accept a separate prediction volume only with an explicit identity registration."""
    require(meta.get("coordinates") == dict(volume_uuid=context["volume"], scale_factor=1) and
            meta.get("source_meta_sha256"), "M7 needs an explicit scale-one CT binding.")
    project = Path(context["project"])
    for item in read(project)["volumes"]:
        name = item.get("location")
        if not name or "://" in name:
            continue
        path = (project.parent / name / "meta.json").resolve()
        if not path.is_file() or sha(path) != meta["source_meta_sha256"]:
            continue
        source = read(path)
        require(source["uuid"] == context["volume"] and
                all(meta[k] == source[k] for k in ("width", "height", "slices", "voxelsize")),
                "M7 and the active CT do not share a voxel frame.")
        return dict(path=str(path), sha256=meta["source_meta_sha256"])
    raise ValueError("The CT registered with this M7 prediction is unavailable or changed.")


def point_request(m7, xyz, cell, context, x, frame=None):
    """M7 pages are indexed ZYX. Marks are volume XYZ. Cell hints are material row, column."""
    require(frame is None or frame == context, "The project changed after picking the focus.")
    path = Path(m7).resolve()
    meta = read(path.parent / "meta.json")
    grid = read(path / ".zarray")
    registration = registered_guide(meta, context) if meta["uuid"] != context["volume"] else None
    require(path.name == "0" and grid["shape"] == [meta["slices"], meta["height"], meta["width"]],
            "Choose M7 level 0 in the active volume's voxel frame.")
    point = np.asarray(xyz, dtype=float)
    require(point.shape == (3,) and np.isfinite(point).all() and (point >= 0).all()
            and (point[::-1] < grid["shape"]).all(), "Mark outside the active M7 volume.")
    require(len(cell) == 2 and all(type(i) is int and 0 <= i < x.shape[k] for k, i in enumerate(cell))
            and x[tuple(cell)][0] >= 0, "Select a valid material row and column.")
    result = dict(m7=str(path), xyz=point.tolist(), cell=list(cell),
                  layout=sha(path / ".zarray"), frame=sha(path.parent / "meta.json"))
    if registration:
        result["ct"] = registration
    if frame:
        result["source"] = "VC3D focus"
    return result


def collection(path, cell):
    doc = read(path)
    rows = list(doc["collections"].values())
    require(str(doc["vc_pointcollections_json_version"]) == "1" and len(rows) == 1
            and len(rows[0]["points"]) == 1, "Choose one VC3D v1 collection with a single mark.")
    if cell is None:
        require("anchor2d" in rows[0], "Supply the material row and column.")
        col, row = rows[0]["anchor2d"]
        require(float(col).is_integer() and float(row).is_integer(), "Supply an integer cell hint.")
        cell = [int(row), int(col)]
    return next(iter(rows[0]["points"].values()))["p"], cell


async def preview(vc, root, archive, cache, original, proposal, mask, mode, expected=None, *,
                  policy=None, mark=None, edit=None, cancel=None, max_extra_limit=None):
    require(proposal or mask, "Provide a proposal or an editable vertex mask.")
    require(mode in ("joint", "repair", "limit", "first", "snaphook") and not (mask and mode == "limit"),
            "Limit mode does not accept additional editable vertices.")
    require((mode == "snaphook") == bool(mark) and (not mark or proposal),
            "A point fit requires a registered guide and one M7 mark.")
    if max_extra_limit is not None:
        require(not mark and np.isfinite(max_extra_limit) and max_extra_limit >= 0,
                "Use a non-negative extra-movement limit with a merge.")
    context = await vc.context()
    surfaces = await vc.surfaces()
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True)
    snapshots = {}
    for role, uid in (("original", original), ("proposal", proposal or original)):
        require(uid in surfaces, f"Unknown {role} surface. Refresh the list.")
        row = surfaces[uid]
        require(row["bound"] and row["store"] == context["store"],
                "Select bound surfaces from the same local store.")
        snapshots[role] = await vc.export(uid, root / role, context["store"])
    require(await vc.context() == context, "The project changed while exporting.")
    if expected:
        require(lifecycle.version_matches(snapshots["original"], expected),
                "Original changed since area selection. Mark it again.")
    if edit:
        finished = sealed(edit / "finished.json")
        require(not finished["cancelled"] and sealed(edit / "edit.json")["context"] == context and
                all(lifecycle.version_matches(snapshots[k], finished[k]) for k in snapshots),
                "Edit snapshot changed or was cancelled.")
        check_copy(edit / "original", root / "original")
        check_copy(edit / "after", root / "proposal")
    src, draft = root / "original", root / "proposal"
    meta, x = geometry(src)
    other, y = geometry(draft)
    for entry in (meta, other):
        editing.same_frame(entry, context)
    require(meta.get("coordinate_binding") == other.get("coordinate_binding") and
            meta["scale"] == other["scale"] and x.shape == y.shape and
            np.array_equal(x[..., 0] >= 0, y[..., 0] >= 0),
            "Different frame or material support. Use two registered grids.")
    if mask:
        shutil.copyfile(mask, root / "permission.tif")
        mask = root / "permission.tif"
    if mark:
        mark = point_request(**mark, context=context, x=x)
    scope = permission(root, x, y, mark)
    require(scope.any(), "Empty permission. Choose an edited copy or mark a region.")
    policy = policy or ("portable" if mode in ("first", "snaphook") else "upstream")
    cancel = cancel or Event()
    try:
        key = await asyncio.to_thread(backend.solve, archive, cache, src, draft, root / "audit",
                                      mask, mode, policy, mark, cancel)
    except asyncio.CancelledError:
        cancel.set()
        raise
    if cancel.is_set():
        raise InterruptedError("Preview cancelled.")
    summary, z = inspect(root, key, mode, mark, max_extra_limit)
    label = "First 0.4" if mode == "first" else ("SnapHook 0.4" if mark else f"{mode} 0.3")
    candidate = materialize(src, root / "candidate.tifxyz", f"{surfaces[original]['name']} · {label}",
                            z, "Sentry " + label)
    data = dict(schema=2, context=context, sources=snapshots, mode=mode, release=key,
                candidate=candidate, policy=policy, mark=mark, files=inventory(root), **summary)
    if max_extra_limit is not None:
        data["max_extra_limit"] = max_extra_limit
    seal(root / "preview.json", data)
    return data


async def publish(vc, root):
    data = read(root / "preview.json")
    if data.get("schema") != 2:
        require(await vc.context() == data["context"], "Project, volume or store changed.")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            old = data["sources"]["original"]
            now = await vc.export(old["uuid"], Path(tmp) / "original", data["context"]["store"])
            require(now["version"] == old["version"], "Original changed since preview.")
        raise ValueError("Legacy 0.3 review. Recreate its preview to use reversible import.")
    return await lifecycle.apply(vc, root)


async def locate(vc, root, role, index=0, *, cell=None, cut=False):
    require(role in ("original", "proposal", "candidate"), "Unknown surface role")
    data = read(root / "preview.json")
    modern = data.get("schema") == 2
    if modern:
        data = checked(root)
    context = await vc.context()
    require(context == data["context"], "Open the original project, store and volume.")
    if cell is None:
        items = review_items(root / "audit")
        require(0 <= index < len(items), "Unknown review item")
        item = items[index]
    else:
        item = dict(label="Material address", row=cell[0], col=cell[1])
    before_import = role == "candidate" and lifecycle.status(root) != "applied"
    active, _ = lifecycle.current(root)
    if before_import:
        require(modern, "No candidate snapshot")
        source = root / "candidate.tifxyz"
        expected = data["sources"]["original"]
    elif role == "candidate":
        source = active / "exported"
        expected = (sealed if modern else read)(active / "verified.json")
    else:
        source = root / role
        expected = data["sources"][role]
    if modern:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            await lifecycle.fresh(vc, expected, root / "original" if before_import else source,
                                  Path(tmp) / "current", role)
    meta, xyz = geometry(source)
    require(before_import or meta["uuid"] == expected["uuid"], "Review object identity changed.")
    r, c = item["row"], item["col"]
    require(0 <= r < xyz.shape[0] and 0 <= c < xyz.shape[1] and xyz[r, c, 0] >= 0,
            "Review point is not on the surface.")
    await vc.activate(expected["uuid"])
    point = dict(zip("xyz", xyz[r, c].tolist()))
    anchor = point
    if before_import:
        values = geometry(root / "original")[1][r, c]
        anchor = dict(zip("xyz", values.tolist()))
    if cut and data.get("mark") and [r, c] == data["mark"]["cell"]:
        point = dict(zip("xyz", data["mark"]["xyz"]))
    elif cut:
        raw = geometry(root / "original")[1]
        events = sections.groups(root / "audit/contacts.csv").get((r, c), ())
        plane, pair = sections.frame(raw, (r, c), events)
        require(pair is not None, "Choose a native crossing group for the aligned cut.")
        point = dict(zip("xyz", plane[0].tolist()))
    actual = await vc.focus(expected["uuid"], point, anchor)
    return dict(**item, point=point, focus=actual, preview_only=before_import)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", help="VC3D --agent-bridge-name or path")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    hold = commands.add_parser("hold", help="Write a tighter mask without modifying a session")
    hold.add_argument("directory", type=Path)
    hold.add_argument("output", type=Path)
    which = hold.add_mutually_exclusive_group(required=True)
    which.add_argument("--cell", nargs=2, type=int)
    which.add_argument("--over", type=float)
    for command in ("edit", "save", "cancel", "preview", "publish", "resume", "undo", "redo",
                    "discard", "locate", "status"):
        sub = commands.add_parser(command)
        sub.add_argument("directory", type=Path)
        if command == "edit":
            sub.add_argument("--original", required=True)
        if command == "preview":
            sub.add_argument("--packet", type=Path, required=True)
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--original")
            source.add_argument("--edit", type=Path, help="Saved working copy session")
            sub.add_argument("--proposal", help="UUID of registered grid. Omit for local repair.")
            sub.add_argument("--mask", type=Path)
            sub.add_argument("--max-extra", type=float, help="Block import if any unrequested move exceeds this many voxels")
            sub.add_argument("--mode", choices=["first", "joint", "limit", "repair", "snaphook"])
            sub.add_argument("--policy", choices=["portable", "upstream"])
            sub.add_argument("--cache", type=Path, default=Path.home() / ".cache/vc3d-sentry")
            sub.add_argument("--m7", type=Path, help="Local bound M7 level 0 (SnapHook)")
            mark = sub.add_mutually_exclusive_group()
            mark.add_argument("--xyz", type=float, nargs=3)
            mark.add_argument("--from-focus", action="store_true", help="Use VC3D's current XYZ focus")
            mark.add_argument("--points", type=Path, help="One VC3D v1 point collection")
            sub.add_argument("--cell", type=int, nargs=2, metavar=("ROW", "COL"))
        if command == "locate":
            sub.add_argument("--role", choices=["original", "proposal", "candidate"], default="candidate")
            sub.add_argument("--cut", action="store_true", help="Focus the same original crossing in every view")
            at = sub.add_mutually_exclusive_group()
            at.add_argument("--index", type=int, default=0)
            at.add_argument("--cell", type=int, nargs=2, metavar=("ROW", "COL"))
        if command == "undo":
            sub.add_argument("--return-to", choices=["original", "proposal"], default="original")
    args = parser.parse_args()
    root = args.directory.resolve() if hasattr(args, "directory") else None
    if args.action in ("status", "hold", "discard"):
        if args.action == "status":
            data = checked(root)
            result = dict(status=lifecycle.status(root), blockers=data["blockers"], exact=data["exact"],
                          policy=data["policy"], directory=str(lifecycle.current(root)[0]))
        elif args.action == "hold":
            result = restrict_extras(root, args.output, cell=args.cell, over=args.over)
        else:
            result = lifecycle.discard(root)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    require(args.socket, "Provide --socket for this VC3D operation.")
    async with Session(args.socket) as vc:
        if args.action == "list":
            result = await vc.surfaces()
        elif args.action == "edit":
            result = await editing.begin(vc, root, args.original)
        elif args.action in ("save", "cancel"):
            result = await editing.finish(vc, root, cancel=args.action == "cancel")
        elif args.action == "preview":
            if args.edit:
                require(args.proposal is None, "Choose a saved edit or a proposal.")
                saved = sealed(args.edit / "finished.json")
                args.original, args.proposal = (saved[k]["uuid"] for k in ("original", "proposal"))
            mode = args.mode or ("first" if backend.identify(args.packet) == backend.FIRST else "joint")
            mark = None
            if args.m7 or args.xyz or args.points or args.cell or args.from_focus:
                focus = {}
                if args.from_focus:
                    focus = await focus_mark(vc, args.original, args.proposal)
                    args.xyz = focus.pop("xyz")
                if args.points:
                    args.xyz, args.cell = collection(args.points, args.cell)
                require(args.m7 and args.xyz and args.cell, "Provide M7, one XYZ and a cell.")
                mark = dict(m7=args.m7, xyz=args.xyz, cell=args.cell, **focus)
            result = await preview(vc, root, args.packet, args.cache, args.original, args.proposal,
                                   args.mask, mode, policy=args.policy, mark=mark, edit=args.edit,
                                   max_extra_limit=args.max_extra)
        elif args.action == "publish":
            result = await publish(vc, root)
        elif args.action in ("resume", "redo"):
            result = await lifecycle.apply(vc, root, redo=args.action == "redo", resume=args.action == "resume")
        elif args.action == "undo":
            result = await lifecycle.undo(vc, root, args.return_to)
        else:
            result = await locate(vc, root, args.role, args.index, cell=args.cell, cut=args.cut)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"Sentry stopped. {exc}") from exc
