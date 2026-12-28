"""Run one verified release per process. First and Joint have conflicting module names."""
import json
from pathlib import Path
import platform
import runpy
import sys
from time import monotonic


def worker():
    folder, policy, operation, *args = sys.argv[1:]
    sys.path.insert(0, folder)
    sys.argv = [str(Path(folder) / "operate.py"), operation, *args]
    # The import order mirrors operate.py, including its private kit03 dependencies.
    if operation in ("merge", "guard"):
        import sentryfirst  # noqa: F401  Load the release-specific kit03 before grid.
    import grid
    sys.addaudithook(grid.deny)
    import numpy
    import scipy
    import tifffile

    if operation == "guard":
        import operate
        import protect
        x, z = (operate.load(Path(path)) for path in args[:2])
        allowed = (x != z).any(2)
        protect.validate(x, z, allowed)
        metrics, _ = protect.summarize(x, z, allowed)
        proof = operate.audit(x, z)[0]
        grid.write(Path(args[2]), dict(input=grid.digest(x), output=grid.digest(z),
                                       details=metrics, exact=proof))
        return
    if policy == "portable":
        import portable
        if operation == "click":
            portable.activate_point()
            identity = portable.POINT_POLICY
        else:
            portable.activate()
            identity = portable.POLICY
    elif policy == "upstream":
        identity = "upstream"
    else:
        raise ValueError("Unknown numeric policy")
    out = Path(args[2])
    start = monotonic()
    if operation == "protect":
        sys.argv = [str(Path(folder) / "protect.py"), *args]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        import operate
        operate.main()
    log = dict(method=operation, policy=identity, platform=platform.system(),
               machine=platform.machine(), python=platform.python_version(),
               numpy=numpy.__version__, scipy=scipy.__version__,
               tifffile=getattr(tifffile, "__version__", "Pillow"), seconds=monotonic()-start)
    with (out.parent / "worker.json").open("x") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    worker()
