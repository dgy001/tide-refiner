"""Keep native editing on a new, bound copy. Preserve the starting revision."""
import asyncio
from pathlib import Path
import tempfile

from audit import check_copy, digest, geometry, materialize, seal, sealed, write
from lifecycle import fresh, lock
from session import require


class NoChanges(ValueError):
    """The working copy has no net edit and the session remains open."""


def same_frame(meta, context):
    require(meta["coordinates"] == dict(volume_uuid=context["volume"], scale_factor=1),
            "Use the active volume's original voxel frame at scale 1.")


async def begin(vc, root, uid):
    ctx = await vc.context()
    row = (await vc.surfaces())[uid]
    require(row["store"] == ctx["store"] and row["bound"], "Select a bound local original.")
    root.mkdir(mode=0o700, parents=True)
    src = root / "original"
    start = await vc.export(uid, src, ctx["store"])
    meta, x = geometry(src)
    same_frame(meta, ctx)
    dst = root / "working.tifxyz"
    work = materialize(src, dst, row["name"] + " · Edit")
    data = dict(context=ctx, original=start, sha=digest(x), working=work["uuid"])
    seal(root / "edit.json", data)
    require(await vc.context() == ctx, "Project changed while starting edit.")
    await vc.insert(dst, work["uuid"], ctx["store"], ["Sentry", "working-copy"])
    snapshot = await vc.export(work["uuid"], root / "before", ctx["store"])
    require(check_copy(dst, root / "before") == digest(x), "Working copy differs from original")
    write(root / "before.json", snapshot)
    await vc.activate(work["uuid"])
    await vc.call("segmentation.enable_editing", enabled=True)
    state = await vc.call("state.get")
    require(state["segmentationEditingEnabled"] and state["activeSurface"]["id"] == work["uuid"],
            "Enable editing on the working copy in VC3D.")
    return data


async def finish(vc, root, cancel=False):
    with lock(root):
        data = sealed(root / "edit.json")
        require(not (root / "finished.json").exists(), "This edit session was already saved.")
        ctx = data["context"]
        uid = data["working"]
        state = await vc.call("state.get")
        require(vc.frame(state, editing=True) == ctx and (state["activeSurface"] or {}).get("id") == uid,
                "Select this session's working copy in the same project.")
        was_editing = state["segmentationEditingEnabled"]
        if was_editing:
            require(not state.get("job"), "Finish the current VC3D job before saving.")
            await vc.job("segmentation.save")
            state = await vc.call("state.get")
            require(vc.frame(state, editing=True) == ctx and state["activeSurface"]["id"] == uid,
                    "Active surface changed during save.")
            await vc.call("segmentation.enable_editing", enabled=False)
        async with asyncio.timeout(60):
            while any(((await vc.call("state.get")).get("autosave") or {}).values()):
                await asyncio.sleep(.15)
        require(await vc.context() == ctx, "Project changed during save.")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            sha = await fresh(vc, data["original"], root / "original", Path(tmp) / "check", "Original")
            require(sha == data["sha"], "Starting grid changed.")
            snapshot = await vc.export(uid, Path(tmp) / "after", ctx["store"])
            meta, y = geometry(Path(tmp) / "after")
            same_frame(meta, ctx)
            _, x = geometry(root / "original")
            if not cancel:
                require(y.shape == x.shape and ((x[..., 0] >= 0) == (y[..., 0] >= 0)).all(),
                        "Grid support changed. Keep this edit as a separate surface.")
                if not (x != y).any():
                    # A native Undo can remove the final change. Restore only the
                    # editing mode that this save disabled, on the same copy.
                    if not was_editing:
                        raise NoChanges("No net changes. Enable editing on the working copy or return to original.")
                    state = await vc.call("state.get")
                    require(vc.frame(state) == ctx and (state.get("activeSurface") or {}).get("id") == uid,
                            "Selection changed. Select the working copy before continuing.")
                    await vc.call("segmentation.enable_editing", enabled=True)
                    state = await vc.call("state.get")
                    require(vc.frame(state, editing=True) == ctx and state["segmentationEditingEnabled"]
                            and (state.get("activeSurface") or {}).get("id") == uid,
                            "Check the working copy and editing mode in VC3D.")
                    raise NoChanges("No net changes. Working copy editing resumed. Edit or return to original.")
            (Path(tmp) / "after").rename(root / "after")
        snapshot["path"] = str(root / "after")
        result = dict(original=data["original"], proposal=snapshot, sha=digest(y), cancelled=cancel,
                      changed=int((x != y).any(2).sum()) if x.shape == y.shape else None)
        seal(root / "finished.json", result)
        if cancel:
            await vc.activate(data["original"]["uuid"])
        return result
