"""Extract only the trusted Sentry solver, never trial fixtures or reference code."""
import hashlib
import io
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

RELEASE = "8c8be0365111b6bd70190f46a8c9f94a4b72f3e22109c934e61bcb3b55294a37"
RUNTIME = "b8671b2248c108394f64b9ecdbbbed53057bc4bcae5a8e4e115d7954cfd4a4db"
FILES = """
LICENSE NOTICES.md windcheck/LICENSE windcheck/selfcross.cpp
batch.cpp clearfull.cpp conic.hpp contact.hpp corals.cpp coupled.cpp link.hpp
nearby.cpp rational.cpp sentry.cpp sweep.cpp tight.cpp tightseek.cpp
clearfull.py corals.py coupled.py forge.py grid.py knot.py native.py nearby.py
nearest.py objcheck.py pinio.py proof.py protect.py rational.py stitch.py
sweep.py tight.py tightseek.py truss.py
""".split()


def prepare(archive: Path, directory: Path):
    payload = archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() not in (RELEASE, RUNTIME):
        raise ValueError("Expected Sentry-0.3.zip or Sentry-0.3-runtime.zip. Check its SHA-256.")
    directory.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as packet:
        for name in FILES:
            target = directory / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(packet.read("Sentry-0.3/" + name))


def use_pillow():
    # VC3D writes LZW compressed planes. tifffile needs imagecodecs to read those.
    return (importlib.util.find_spec("tifffile") is None or
            (importlib.util.find_spec("imagecodecs") is None and
             importlib.util.find_spec("PIL") is not None))


def make_runtime(packet, dest):
    """Produce a reproducible code-only packet with upstream notices and no sample arrays."""
    payload = packet.read_bytes()
    if hashlib.sha256(payload).hexdigest() != RELEASE:
        raise ValueError("Use the original Sentry 0.3 packet")
    with zipfile.ZipFile(io.BytesIO(payload)) as source, zipfile.ZipFile(dest, "x") as target:
        for name in sorted(FILES):
            path = "Sentry-0.3/" + name
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            target.writestr(info, source.read(path))


FIRST = "ea139ccdb513506a1515b45f7382a8b44f4c24f98e47fe1748e00edd63b479ba"


def identify(archive):
    with archive.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    if value not in (FIRST, RUNTIME, RELEASE):
        raise ValueError("Wrong Sentry runtime. Check the archive's SHA-256.")
    return value


def prepare_first(archive, directory):
    payload = archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() != FIRST:
        raise ValueError("Expected Sentry-First-0.4-runtime.zip. Check its SHA-256.")
    directory.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as packet:
        for name in packet.namelist():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unexpected runtime path")
            if path.suffix in (".py", ".cpp", ".hpp"):
                target = directory / path
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(packet.read(name))


def _run(command, src, env, stream, cancel):
    if cancel and cancel.is_set():
        raise InterruptedError("Preview cancelled.")
    with subprocess.Popen(command, cwd=src, env=env, stdout=stream,
                          stderr=subprocess.STDOUT, start_new_session=True) as process:
        while process.poll() is None:
            try:
                process.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                if cancel and cancel.is_set():
                    # Only this private solver and its compiler children receive the signal.
                    try:
                        os.killpg(process.pid, signal.SIGINT)
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    raise InterruptedError("Preview cancelled before import.")
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)


def solve(archive, cache, original, proposal, output, mask, mode, policy, mark=None, cancel=None):
    """Preserve the upstream CLI contracts. Restrict optional point fits to a registered guide."""
    key = identify(archive)
    first = key == FIRST
    if (first and mode not in ("first", "snaphook")) or (
            not first and mode not in ("joint", "repair", "limit")):
        raise ValueError("Choose First 0.4 for First / SnapHook, or Sentry 0.3 for Joint / Repair / Limit.")
    if (mode == "snaphook") != bool(mark):
        raise ValueError("SnapHook requires one mark, a registered proposal and a local M7 volume.")
    if policy not in ("upstream", "portable"):
        raise ValueError("Select a supported numerical policy.")
    cache = cache.resolve()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o022:
        raise ValueError("Select a private build cache owned by you.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        src = Path(temp) / "runtime"
        (prepare_first if first else prepare)(archive, src)
        if use_pillow():
            shutil.copyfile(Path(__file__).with_name("planes.py"), src / "tifffile.py")
        env = dict(os.environ, PIN_BUILD=str(cache), OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [sys.executable, "-Bs", Path(__file__).with_name("worker.py").resolve(),
                   src, policy]
        if mark:
            command.extend(["click", original, mark["m7"], output, "--guide", proposal,
                            "--method", "SnapHook", "--xyz", *map(str, mark["xyz"]),
                            "--cell", *map(str, mark["cell"])])
        else:
            command.extend(["merge" if first else "protect", original, proposal, output])
            if not first:
                command.extend(["--mode", mode])
            if mask:
                command.extend(["--editable", mask])
        import fcntl
        # forge.py publishes each .so and its receipt separately.
        with (cache / "compile.lock").open("a") as lock:
            if cancel is None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            else:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if cancel.wait(.2):
                            raise InterruptedError("Preview cancelled while waiting for the solver.")
            log = output.parent / "solver.log"
            with log.open("x") as stream:
                try:
                    _run(command, src, env, stream, cancel)
                    if mark:
                        _run([*command[:5], "guard", original, output / "candidate.tifxyz",
                              output.parent / "endpoint.json"], src, env, stream, cancel)
                    if not first:
                        _run([sys.executable, "-Bs", src / "proof.py", original,
                              output / "accepted.tifxyz", output / "exact.json"], src, env, stream, cancel)
                except subprocess.CalledProcessError as e:
                    detail = log.read_text(errors="replace").strip().splitlines()
                    raise ValueError(f"{detail[-1] if detail else e}. See {log}") from e
    if identify(archive) != key:
        raise ValueError("Solver packet changed during preview.")
    return key


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=make_runtime.__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_runtime(args.packet, args.output)
