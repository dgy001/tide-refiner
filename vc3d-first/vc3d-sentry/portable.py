"""Fixed-order binary64 kernels for a single, isolated Sentry worker."""
import ctypes as c
from decimal import Decimal, localcontext
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from numerics import source

HERE = Path(__file__).resolve().parent
POLICY = "first-fp64-v1"


def build():
    folder = Path(os.environ.get("SENTRY_LBFGSB", HERE / "numerics" / "scipy"))
    source.check(folder)
    cache = Path(os.environ["PIN_BUILD"]).resolve()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    cc = os.environ.get("CC", "cc")
    version = subprocess.check_output([cc, "--version"], text=True)
    darwin = sys.platform == "darwin"
    flags = ["-std=c11", "-O2", "-ffp-contract=off", "-fno-fast-math", "-fPIC",
             "-dynamiclib" if darwin else "-shared"]
    header = HERE / "numerics" / "blaslapack_declarations.h"
    manifest = dict(scipy=source.FILES, header=source.sha(header), compiler=version,
                    machine=platform.machine(), system=sys.platform, flags=flags)
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    path = cache / ("setulb-" + signature[:20] + (".dylib" if darwin else ".so"))
    receipt = path.with_suffix(".json")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp) / path.name
            subprocess.run([cc, *flags, "-I", header.parent, folder / "lbfgsb.c",
                            "-o", out, "-lm"], check=True)
            note = out.with_suffix(".json")
            note.write_text(json.dumps(dict(digest=source.sha(out), build=manifest), indent=2))
            note.replace(receipt)
            out.replace(path)
    saved = json.loads(receipt.read_text())
    if saved["build"] != manifest or saved["digest"] != source.sha(path):
        raise ValueError("Mismatched numerical kernel. Select a fresh private build cache.")
    return path


@lru_cache(maxsize=1)
def library():
    fn = c.CDLL(str(build())).setulb
    i, f, p = c.c_int, c.c_double, c.c_void_p
    fn.argtypes = [i, i, p, p, p, p, p, p, f, f, p, p, p, p, p, p, i, p]
    fn.restype = None
    return fn


def minimize(fun, x0, *, args, method, jac, options):
    """Drive the upstream setulb API for Sentry's unconstrained, analytic-gradient calls."""
    if method != "L-BFGS-B" or jac is not True or set(options) != {
            "maxiter", "ftol", "gtol", "maxcor", "maxls"}:
        raise ValueError("Unsupported optimizer request")
    x = np.array(x0, dtype=np.float64, order="C", copy=True)
    n, m = x.size, int(options["maxcor"])
    if x.ndim != 1 or not 0 < n <= 1_000_000 or not 1 <= m <= 64:
        raise ValueError("Invalid displacement vector")
    lo, hi, grad = (np.zeros(n, np.float64) for _ in range(3))
    nbd, iwa, task, logical, saved, line = (np.zeros(k, np.int32) for k in (n, 3*n, 2, 4, 44, 2))
    wa = np.zeros(2*m*n + 5*n + 11*m*m + 8*m, np.float64)
    ds = np.zeros(29, np.float64)
    value = c.c_double()
    factr = options["ftol"] / np.finfo(float).eps
    call = library()
    params = (n, m, x.ctypes.data, lo.ctypes.data, hi.ctypes.data, nbd.ctypes.data,
              c.byref(value), grad.ctypes.data, factr, options["gtol"], wa.ctypes.data,
              iwa.ctypes.data, task.ctypes.data, logical.ctypes.data, saved.ctypes.data,
              ds.ctypes.data, options["maxls"], line.ctypes.data)
    nit = nfev = 0
    while True:
        call(*params)
        if task[0] == 3:
            value.value, grad[:] = fun(x, *args)
            nfev += 1
        elif task[0] == 1:
            nit += 1
            if nit >= options["maxiter"]:
                task[:] = (5, 504)
            if nfev > 15000:
                task[:] = (5, 502)
        elif task[0] == 7 or not np.isfinite(x).all():
            raise ValueError(f"Invalid setulb state {task}")
        else:
            return SimpleNamespace(x=x, nfev=nfev, nit=nit, status=int(task[0]))


@lru_cache(maxsize=4)
def weights(sigma):
    # SciPy's order-zero kernel, radius round(4*sigma), one rounding per coefficient.
    with localcontext() as ctx:
        ctx.prec = 60
        sd = Decimal(str(sigma))
        w = [(-Decimal(i*i) / (2*sd*sd)).exp() for i in range(int(4*sigma + .5) + 1)]
        total = w[0] + 2*sum(w[1:])
        return tuple(float(v / total) for v in w)


def gaussian_filter(array, sigma, *, mode):
    """Separable, zero-extended smoothing for the three registered seed radii."""
    scales = (sigma,) * array.ndim if np.isscalar(sigma) else sigma
    if (len(scales) != array.ndim or mode != "constant" or array.dtype != np.float64 or
            any(s not in (0, 1.5, 2.5, 3.5) for s in scales)):
        raise ValueError("Unsupported Sentry seed filter")
    out = array
    for axis, s in enumerate(scales):
        if not s:
            continue
        values = np.moveaxis(out, axis, 0)
        w = weights(s)
        radius = len(w) - 1
        padded = np.pad(values, [(radius, radius)] + [(0, 0)] * (array.ndim - 1))
        end = radius + len(values)
        acc = values * w[0]
        for j in range(radius, 0, -1):
            pair = padded[radius-j:end-j] + padded[radius+j:end+j]
            acc += pair * w[j]
        out = np.moveaxis(acc, 0, axis)
    return out


def activate():
    """Use this only in the disposable worker, after importing sentryfirst."""
    import coupled
    import knot
    library()
    coupled.minimize = minimize
    knot.gaussian_filter = gaussian_filter


POINT_POLICY = "first-point-fp64-v1"


def dot_rows(a, b):
    """Three Cartesian terms in index order. No platform-dependent dot dispatch."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Expected one XYZ per row")
    return (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]) + a[:, 2] * b[:, 2]


def barycentric(weights, vectors):
    result = np.zeros(3, np.float64)
    for weight, vertex in zip(weights, vectors, strict=True):
        result += float(weight) * vertex
    return result


def activate_point():
    """Stabilize SnapHook's mark penalty and optimizer in the separate click runtime."""
    import bearing
    import brush
    import coupled
    import hook
    import pinpoint

    library()
    coupled.minimize = minimize
    bearing.dot = pinpoint.dot = dot_rows

    class FixedMark(hook.Mark):
        def bind(self, frame, hint, mode):
            if not super().bind(frame, hint, mode):
                return False
            self.wish = frame.q - barycentric(self.weights, self.raw[self.ids])
            return True

        def evaluate(self, d, args):
            value, grad = coupled.Patch.evaluate(self, d, args[:7])
            residual = barycentric(self.weights, d.reshape(-1, 3)[self.ids]) - self.wish
            grad.reshape(-1, 3)[self.ids] += 2. * args[7] * self.weights[:, None] * residual
            squared = sum(float(v) * float(v) for v in residual)
            return value + args[7] * squared, grad

    def exact(frame, disp, sigma=1.12):
        indices, weights = tuple(frame.cells.T), frame.weights
        residual = frame.shift - barycentric(weights, disp[indices])
        exponent = -.5 * (frame.r / sigma) ** 2
        shape = np.zeros_like(exponent)
        with localcontext() as ctx:
            ctx.prec = 60
            shape[frame.region] = [float(Decimal.from_float(float(v)).exp()) for v in exponent[frame.region]]
        return disp + shape[..., None] * residual / max(1.e-8, np.sum(weights * shape[indices]))

    brush.Frame.exact = exact
    hook.Mark = FixedMark
