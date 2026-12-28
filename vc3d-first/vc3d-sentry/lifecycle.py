"""Revision-checked import, retirement and recovery through VC3D's project API."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil
import tempfile
import uuid

from audit import check_copy, checked, files, geometry, read, seal, sealed, write
from session import require


@contextmanager
def lock(root):
    with (root / ".operation.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This review is already being used.") from exc
        yield


def version_matches(a, b):
    return all(a[k] == b[k] for k in ("version", "geometryRevision", "uuid", "store"))


async def fresh(vc, snapshot, source, check, tag):
    now = await vc.export(snapshot["uuid"], check, snapshot["store"])
    require(version_matches(now, snapshot), f"{tag} changed since preview. Make a new preview.")
    return check_copy(source, check)


async def recheck(vc, root, data):
    context = data["context"]
    require(await vc.context() == context, "Project, volume or store changed.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for pos, role in enumerate(("original", "proposal")):
            sha = await fresh(vc, data["sources"][role], root / role, Path(tmp) / role, role)
            require(sha == data["inputs"][pos], f"Different {role} grid")
    require(await vc.context() == context, "Project changed during verification.")


def current(root):
    """Keep each application receipt immutable, even after repeated undo/redo."""
    directory = root
    n = 0
    while (root / f"redo-{n+1:04d}").is_dir():
        n += 1
        directory = root / f"redo-{n:04d}"
    return directory, n


def candidate_name(root, data):
    """Redo assigns a fresh ID and name without changing the sealed preview."""
    active, n = current(root)
    if not n or data.get("schema") != 2:
        return data["candidate"]["name"]
    meta = sealed(active / "applying.json")["meta"]
    if (active / "verified.json").exists():
        require(sealed(active / "verified.json")["uuid"] == meta["uuid"], "Different redo identity.")
    return meta["name"]


def status(root):
    active, _ = current(root)
    if (root / "discarded.json").exists():
        return "discarded"
    for name, label in (("undone", "undone"), ("retiring", "retiring"), ("verified", "applied"),
                        ("applying", "applying")):
        if (active / f"{name}.json").exists():
            return label
    return "preview"


def discard(root):
    with lock(root):
        data = checked(root)
        require(status(root) == "preview", "Only a pending preview can be discarded")
        seal(root / "discarded.json", dict(sha=data["sha"]))
        return "Preview discarded. Project surfaces are unchanged."


def tags(data, uid):
    return ["Sentry", "needs-review", "inspect", data["mode"], "sentry-" + uid[:12]]


def stage(root, data, redo):
    active, n = current(root)
    src = root / "candidate.tifxyz"
    if redo:
        require(status(root) == "undone", "Undo the last application before redoing it.")
        previous = sealed(active / "undone.json")
        require(previous["sha"] == data["sha"], "Different undo receipt")
        active = root / f"redo-{n+1:04d}"
        with tempfile.TemporaryDirectory(dir=root) as temp:
            plan = Path(temp) / "application"
            copy = plan / "candidate.tifxyz"
            shutil.copytree(src, copy)
            meta = read(copy / "meta.json")
            uid = str(uuid.uuid4())
            meta.update(uuid=uid, name=meta["name"].rsplit(" ", 1)[0] + " " + uid[:8])
            (copy / "meta.json").unlink()
            write(copy / "meta.json", meta)
            seal(plan / "applying.json", dict(meta=meta, files=files(copy)))
            plan.rename(active)
    else:
        require(status(root) == "preview" and not n, "This preview has already been used.")
        seal(active / "applying.json", dict(meta=data["candidate"], files=data["files"]["candidate.tifxyz"]))
    return active


def staging(root, data):
    active, n = current(root)
    saved = sealed(active / "applying.json")
    folder = active / "candidate.tifxyz"
    meta, _ = geometry(folder)
    require(saved["files"] == files(folder) and saved["meta"] == meta, "Application copy changed")
    source = data["candidate"]
    require(meta == dict(source, uuid=meta["uuid"], name=meta["name"]) and
            (n or meta == source) and
            all(saved["files"][k] == v for k, v in data["files"]["candidate.tifxyz"].items()
                if k != "meta.json"), "Different import geometry")
    require(meta["uuid"] not in [s["uuid"] for s in data["sources"].values()],
            "Refusing to replace a source.")
    return active, folder, meta["uuid"]


async def verify_candidate(vc, active, folder, uid, data):
    row = (await vc.surfaces(uid))[uid]
    store = data["context"]["store"]
    require(row["bound"] and row["writable"] and row["store"] == store and
            set(row["tags"]) == set(tags(data, uid)) and row["name"] == read(folder / "meta.json")["name"],
            "Candidate was modified, retagged or moved. Keep it and make a new preview.")
    with tempfile.TemporaryDirectory(dir=active) as tmp:
        output = Path(tmp) / "exported"
        now = await vc.export(uid, output, store)
        require(now["version"]["version"] == 1 and now["version"]["store"] == data["context"]["store_uuid"]
                and check_copy(folder, output) == data["sha"], "Candidate has later edits or different content.")
        if (active / "verified.json").exists():
            require(version_matches(now, sealed(active / "verified.json")), "Candidate version changed")
            check_copy(active / "exported", output)
        else:
            if (active / "exported").exists():
                check_copy(active / "exported", output)
            else:
                output.rename(active / "exported")
            now["path"] = str(active / "exported")
            seal(active / "verified.json", now)
    return now


async def apply(vc, root, redo=False, resume=False):
    with lock(root):
        data = checked(root, approve=True)
        await recheck(vc, root, data)
        if resume:
            require(status(root) == "applying", "No interrupted import")
        else:
            stage(root, data, redo)
        active, folder, uid = staging(root, data)
        rows = await vc.surfaces()
        if uid not in rows:
            require(not (active / "import.json").exists(), "Imported surface is missing.")
            with tempfile.TemporaryDirectory(dir=root) as temp:
                staged = Path(temp) / "surface"
                shutil.copytree(folder, staged)
                require(files(staged) == sealed(active / "applying.json")["files"] and
                        check_copy(staged, folder) == data["sha"], "Changed staging area.")
                require(await vc.context() == data["context"], "Project changed before import.")
                result = await vc.insert(staged, uid, data["context"]["store"], tags(data, uid))
                write(active / "import.json", result)
        else:
            require(resume, "Candidate already exists.")
        await verify_candidate(vc, active, folder, uid, data)
        await recheck(vc, root, data)
        return await vc.activate(uid)


async def check_applied(vc, root):
    """Check the saved review against the project without selecting or importing."""
    with lock(root):
        data = checked(root)
        require(status(root) == "applied", "Review state changed. Refresh.")
        await recheck(vc, root, data)
        active, folder, uid = staging(root, data)
        receipt = sealed(active / "verified.json")
        require(uid == receipt["uuid"] and uid in await vc.surfaces(), "Candidate missing or replaced.")
        await verify_candidate(vc, active, folder, uid, data)
        require(await vc.context() == data["context"], "Project changed during verification.")


async def undo(vc, root, return_to="original"):
    """Retire only an unmodified object created by this application. Never delete files."""
    with lock(root):
        require(return_to in ("original", "proposal"), "Choose an input to restore.")
        data = checked(root)
        require(status(root) in ("applied", "retiring"), "No live repair to undo.")
        await recheck(vc, root, data)
        active, folder, uid = staging(root, data)
        verified = sealed(active / "verified.json")
        require(verified["uuid"] == uid and verified["version"]["version"] == 1,
                "Unexpected repair identity or version.")
        intent = active / "retiring.json"
        if intent.exists():
            plan = sealed(intent)
            require(plan["uid"] == uid, "Wrong undo target")
            return_to = plan["restore"]
        rows = await vc.surfaces()
        back = data["sources"][return_to]["uuid"]
        if uid in rows:
            require(rows[uid]["active"] or (intent.exists() and rows[back]["active"]),
                    "Activate the verified candidate before undoing it.")
            await verify_candidate(vc, active, folder, uid, data)
            if not intent.exists():
                seal(intent, dict(uid=uid, restore=return_to, version=verified["version"]))
            await vc.activate(back)
            require(await vc.context() == data["context"], "Project changed during undo.")
            await verify_candidate(vc, active, folder, uid, data)
            require(await vc.context() == data["context"], "Project changed before retirement.")
            removed = await vc.retire(uid)
        else:
            require(intent.exists(), "The candidate was retired outside this session.")
            removed = dict(recovered=True)
        await vc.activate(back)
        await recheck(vc, root, data)
        result = dict(retired=uid, restored=back, sha=data["sha"], receipt=removed)
        seal(active / "undone.json", result)
        return result
