"""Offline entry point for the standalone First companion."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

TOOLS = Path(__file__).resolve().parent
BASE = TOOLS.parents[1]
FIRST = BASE / "runtime/Sentry-First-0.4-runtime.zip"
JOINT = BASE / "runtime/Sentry-0.3-runtime.zip"
CACHE = BASE / "cache"
sys.path.insert(0, str(TOOLS))


def application(path=None):
    if path is None:
        path = BASE.parent / "VC3D.app" if sys.platform == "darwin" else BASE / "VC3D.AppImage"
    if path.suffix == ".app":
        path = path / "Contents/MacOS/VC3D"
    return path.expanduser().resolve(strict=True)


def doctor():
    import json
    import platform
    import numpy
    import scipy
    import tifffile
    import imagecodecs
    import numcodecs
    from PIL import Image
    import backend
    from session import require
    from numerics import source
    sys.path.insert(0, str(TOOLS / "tests"))
    import canary
    print("First 0.4  / ", sys.platform, platform.machine(), platform.python_version(), flush=True)
    require(backend.identify(FIRST) == backend.FIRST and backend.identify(JOINT) == backend.RUNTIME,
            "Damaged release")
    source.check(TOOLS / "numerics/scipy")
    installed = BASE / "installed.json"
    if installed.is_file():
        recorded = json.loads(installed.read_text())
        for name, expected in recorded.items():
            path = BASE / name
            require(not path.is_symlink() and path.resolve().is_relative_to(BASE) and source.sha(path) == expected,
                    f"Changed installation component {name}")
        print("Verified installed components", len(recorded), flush=True)
    print("First ZIP", backend.FIRST, "\nJoint ZIP", backend.RUNTIME, flush=True)
    for name, default in (("CC", "cc"), ("CXX", "c++")):
        cmd = os.environ.get(name, default)
        print(name, subprocess.check_output([cmd, "--version"], text=True).splitlines()[0], flush=True)
    for mod in (numpy, scipy, tifffile, imagecodecs, numcodecs, Image):
        print(mod.__name__, mod.__version__, flush=True)
    print("Checking fixed-order solver on a synthetic crossing...", flush=True)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        record = canary.run(Path(tmp), FIRST, CACHE)
        print("XYZ", record["sha"], flush=True)
        require(not record["blockers"] and record["sha"] == canary.EXPECTED and
                record["exact"] == dict(before=19, after=0, removed=19, new=0),
                "Different numerical result. Preserve this digest and review the compiler and platform.")
    print("PASS   19 crossings removed   0 introduced", flush=True)


def companion(script, argv):
    return subprocess.call([sys.executable, "-Bs", TOOLS / script, *argv])


def launch(args):
    if args.group is not None and not args.review:
        raise ValueError("Choose a review before selecting a group.")
    if not args.project:
        import tkinter as tk
        from tkinter import filedialog
        picker = tk.Tk()
        picker.withdraw()
        selection = filedialog.askopenfilename(parent=picker, title="Choose a VC3D project for Sentry First",
                                               filetypes=[("VC3D project", "*.vcproj")])
        picker.destroy()
        if not selection:
            return 0
        args.project = Path(selection)
    project = args.project.expanduser().resolve(strict=True)
    if project.suffix != ".vcproj":
        raise ValueError("Choose a local .vcproj file.")
    path = application(args.vc3d)
    command = [path]
    if path.suffix == ".AppImage":
        command.extend(["--appimage-extract-and-run", "VC3D"])
    # A new socket is private to this launch. Closing the panel leaves VC3D running.
    folder = Path(tempfile.mkdtemp(prefix="vc-first-", dir="/tmp"))
    endpoint = folder / "local-vc"
    env = dict(os.environ)
    if path.suffix == ".AppImage":
        # This AppImage retains a content-addressed extraction. Reuse it across launches.
        host = CACHE / "vc3d"
        host.mkdir(mode=0o700, parents=True, exist_ok=True)
        if host.is_symlink() or host.stat().st_uid != os.getuid() or host.stat().st_mode & 0o077:
            raise ValueError("VC3D needs a private extraction cache")
        env["TMPDIR"] = str(host)
    child = subprocess.Popen([*command, "--agent-bridge-name", str(endpoint), "--project", project],
                             env=env, start_new_session=True)
    print(f"Project {project}\nSocket {endpoint}", flush=True)
    start = time.monotonic()
    while not endpoint.is_socket():
        if child.poll() is not None or time.monotonic() - start > 120:
            raise RuntimeError("VC3D did not open the local bridge. Check startup messages.")
        time.sleep(.15)
    controls = ["--socket", endpoint, "--packet", FIRST, "--cache", CACHE,
                "--joint", JOINT, "--workspace", args.workspace]
    if args.review:
        controls.extend(["--review", args.review])
    if args.m7:
        controls.extend(["--m7", args.m7])
    if args.group is not None:
        controls.extend(["--group", str(args.group)])
    if args.ct:
        controls.extend(["--ct", args.ct])
    return companion("panel.py", controls)


def main():
    os.umask(0o077)
    if sys.argv[1:2] in (["panel"], ["cli"]):
        panel = sys.argv[1] == "panel"
        args = list(sys.argv[2:])
        if panel or "preview" in args:
            options = {a.partition("=")[0] for a in args}
            if "--packet" not in options:
                modes = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
                modes.add_argument("--mode")
                mode = modes.parse_known_args(args)[0].mode
                args.extend(["--packet", JOINT if mode in ("joint", "repair", "limit") else FIRST])
            if "--cache" not in options:
                args.extend(["--cache", CACHE])
            if panel and "--joint" not in options:
                args.extend(["--joint", JOINT])
        return companion("panel.py" if panel else "repair.py", args)
    if sys.argv[1:2] == ["compare"]:
        return companion("compare.py", sys.argv[2:])
    if sys.argv[1:2] == ["fieldtest"]:
        return companion("tests/fieldtest.py", sys.argv[2:])
    if sys.argv[1:2] == ["selftest"]:
        return companion("tests/selftest.py", sys.argv[2:])
    if sys.argv[1:2] == ["replay"]:
        return companion("tests/replay.py", sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("doctor", help="Check releases, compilation, numerical result and geometry audit")
    actions.add_parser("test", help="Run the offline regression suite")
    actions.add_parser("panel", help="Show controls for an existing local session")
    actions.add_parser("cli", help="Edit, preview, publish, inspect, undo or redo")
    actions.add_parser("compare", help="Measure coordinate differences at identical addresses")
    actions.add_parser("fieldtest", help="Rebuild a development comparison in VC3D, then verify the reopened exports")
    actions.add_parser("selftest", help="Verify two VC3D processes in an isolated synthetic project")
    actions.add_parser("replay", help="Verify frozen snapshots offline")
    start = actions.add_parser("open", help="Start VC3D and its surface repair panel")
    start.add_argument("project", type=Path, nargs="?", help="Omit for a native file chooser")
    start.add_argument("--group", type=int, help="Preselect an original crossing group in --review")
    start.add_argument("--vc3d", type=Path, help="VC3D executable or Linux AppImage")
    start.add_argument("--workspace", type=Path, default=Path.home() / "VC3D-repairs")
    start.add_argument("--review", type=Path, help="Open an existing edit or review directory")
    start.add_argument("--ct", type=Path, help="Display the project’s local grayscale CT behind the sections")
    start.add_argument("--m7", type=Path, help="Default local binary M7 level 0 for point fits")
    args = parser.parse_args()
    if args.action == "test":
        return subprocess.call([sys.executable, "-IB", "-m", "unittest", "discover",
                                "-s", TOOLS / "tests", "-p", "test_*.py", "-v"])
    if args.action == "doctor":
        return doctor()
    return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
