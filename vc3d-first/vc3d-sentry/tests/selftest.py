"""Exercise an installed VC3D twice with a private, synthetic fixture and no user project."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

TOOLS = Path(__file__).resolve().parents[1]
BASE = TOOLS.parents[1]
sys.path[:0] = [str(TOOLS), str(TOOLS / "tests")]
import canary
from launch import application
from repair import (Session, check_copy, checked, digest, geometry, lifecycle, preview, publish,
                    require, sealed, tifffile, write)


def sample(root):
    name = "synthetic-" + uuid.uuid4().hex
    volume = root / "volume"
    level = volume / "0"
    level.mkdir(parents=True)
    write(volume / "meta.json", dict(type="vol", uuid=name, name="Synthetic strips",
          format="zarr", width=256, height=256, slices=256, voxelsize=10, min=0, max=255))
    write(volume / ".zgroup", dict(zarr_format=2))
    write(level / ".zarray", dict(zarr_format=2, shape=[256]*3, chunks=[64]*3, dtype="|u1",
          compressor=None, fill_value=0, order="C", filters=None, dimension_separator="."))
    # The volume is intentionally empty. The whole-grid repair is geometric.
    canary.inputs(root)
    ids = {}
    for role in ("original", "proposal"):
        path = root / role
        meta, xyz = geometry(path)
        valid = xyz[..., 0] >= 0
        ids[role] = str(uuid.uuid4())
        meta.update(uuid=ids[role], name="Synthetic " + role,
                    coordinates=dict(volume_uuid=name, scale_factor=1),
                    bbox=[xyz[valid].min(0).tolist(), xyz[valid].max(0).tolist()])
        (path / "meta.json").write_text(json.dumps(meta))
        tifffile.imwrite(path / "mask.tif", valid.astype("u1") * 255, metadata=None)
    return volume, name, ids


@asynccontextmanager
async def instance(exe, root, index):
    home = root / ("profile-" + str(index))
    home.mkdir(mode=0o700)
    settings = home / "config"
    settings.mkdir()
    (settings / "VC3D.ini").write_text("[viewer]\nusername=offline-test\nremote_cache_dir=" +
        str(home / "cache") + "\n[project]\nshow_open_data_catalog_on_startup=false\nauto_open=0\n")
    command = [exe]
    if exe.suffix == ".AppImage":
        command += ["--appimage-extract-and-run", "VC3D"]
    with tempfile.TemporaryDirectory(prefix="first-test-", dir="/tmp") as temp:
        env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(settings), XDG_CACHE_HOME=str(home / "cache"),
                   TMPDIR=temp, VC3D_CONFIG_DIR=str(settings), XDG_RUNTIME_DIR=temp,
                   QT_QPA_PLATFORM="offscreen", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        name = "test-" + uuid.uuid4().hex[:8]
        address = Path(temp) / name
        log = home / "vc3d.log"
        with log.open("x") as f:
            process = subprocess.Popen([*command, "--agent-bridge-name", str(address), "--cache-size", "1"],
                                       env=env, cwd=home, stdout=f, stderr=f, start_new_session=True)
            try:
                deadline = time.monotonic() + 120
                while not address.is_socket():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"No private bridge. See {log}")
                    await asyncio.sleep(.2)
                async with Session(str(address)) as vc:
                    yield vc
            finally:
                # Only the offscreen process group created here, after exporting and switching away.
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                    except ProcessLookupError:
                        process.wait(timeout=10)


async def exercise(args):
    os.umask(0o077)
    root = args.directory.expanduser().resolve()
    root.mkdir(mode=0o700, parents=True)
    exe = application(args.vc3d)
    volume, name, ids = sample(root)
    project = root / "Synthetic.vcproj"
    review = root / "review"
    print("Starting isolated offscreen VC3D...", flush=True)
    async with instance(exe, root, 1) as vc:
        await vc.call("project.create", path=str(project), volume=str(volume))
        await vc.call("volume.open", path=str(project))
        context = await vc.context()
        require(context["project"] == str(project) and context["volume"] == name, "Wrong test project")
        for role, uid in ids.items():
            await vc.insert(root / role, uid, context["store"], ["synthetic", role])
        await vc.activate(ids["original"])
        data = await preview(vc, review, args.packet, args.cache, ids["original"], ids["proposal"],
                             root / "permission.tif", "first", policy="portable")
        require(set(await vc.surfaces()) == set(ids.values()), "Preview modified the project")
        for pos, role in enumerate(ids):
            require(digest(geometry(root / role)[1]) == data["inputs"][pos], "Input changed on import")
        require(data["sha"] == canary.EXPECTED and not data["blockers"] and
                data["exact"] == dict(before=19, after=0, removed=19, new=0), "Unexpected self-test result")
        first = (await publish(vc, review))["id"]
        await lifecycle.undo(vc, review, "proposal")
        rows = await vc.surfaces()
        require(rows[ids["proposal"]]["active"] and set(rows) == set(ids.values()), "Incorrect undo")
        second = (await lifecycle.apply(vc, review, redo=True))["id"]
        require(first != second, "Expected a new ID after redo")
        print("Verified preview, import, export, undo and redo. Restarting VC3D...", flush=True)
        other = root / "Empty.vcproj"
        await vc.call("project.create", path=str(other), volume=str(volume))
        await vc.call("volume.open", path=str(other))
        require((await vc.context())["project"] == str(other), "Checkpoint failed")
    async with instance(exe, root, 2) as vc:
        await vc.call("volume.open", path=str(project))
        require(await vc.context() == context, "Project identity changed on restart")
        require(set(await vc.surfaces()) == {*ids.values(), second}, "Unexpected objects after restart")
        await lifecycle.recheck(vc, review, checked(review, approve=True))
        active, folder, uid = lifecycle.staging(review, data)
        require(second == uid == sealed(active / "verified.json")["uuid"], "Wrong candidate")
        await vc.activate(uid)
        await lifecycle.verify_candidate(vc, active, folder, uid, data)
        receipt = await vc.export(uid, root / "reopened", context["store"])
        receipt["sha"] = check_copy(folder, root / "reopened")
        require(receipt["sha"] == canary.EXPECTED, "Different grid after restart")
        await vc.call("volume.open", path=str(other))
        require((await vc.context())["project"] == str(other), "Checkpoint failed")
    write(root / "verified.json", dict(exact=data["exact"], original=ids["original"], proposal=ids["proposal"],
                                       retired=first, reopened=receipt, context=context))
    print("PASS   VC3D across two independent processes  ", receipt["sha"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="New private directory for synthetic project and evidence")
    p.add_argument("--vc3d", type=Path)
    p.add_argument("--packet", type=Path, default=BASE / "runtime/Sentry-First-0.4-runtime.zip")
    p.add_argument("--cache", type=Path, default=BASE / "cache")
    asyncio.run(exercise(p.parse_args()))
