"""Command line interface for Surface Ink."""

import argparse
import json
from pathlib import Path

from . import __version__
from .experiment import build, score
from .render import compare, quick
from .scoring import evaluate
from .surface import MODES, prepare
from .volume import convert


def parser():
    parent = argparse.ArgumentParser(
        prog="surfink", description="Fit CT surface offsets and read ink at fixed UV coordinates."
    )
    parent.add_argument("--version", action="version", version=__version__)
    parts = parent.add_subparsers(dest="command", required=True)

    def cmd(name, help_text, *args):
        sub = parts.add_parser(name, help=help_text, description=help_text)
        for key in args:
            sub.add_argument(key, type=Path)
        return sub

    def train_options(q):
        q.add_argument("--steps", type=int, default=3200)
        q.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 89])

    def score_options(q):
        q.add_argument("--block", type=int, default=512, help="block edge in original pixels")
        q.add_argument("--rounds", type=int, default=1500, help="zero disables intervals")

    for name, desc in [
        ("convert", "Unpack a local surface volume into high-byte NPY planes"),
        ("quick", "Render CT contrast, offsets and optional geometry checks without weights"),
        ("prepare", "Compute reader features, continuous offsets and support maps"),
    ]:
        q = cmd(name, desc, "source", "out")
        q.add_argument("--array", help="array path inside a local Zarr group, for example 0")
        if name != "convert":
            q.add_argument("--mask", type=Path, help="full-resolution papyrus support")
        if name == "prepare":
            q.add_argument("--modes", nargs="+", choices=MODES, default=["raw", "local", "air"])
        if name == "quick":
            q.add_argument(
                "--check", action="store_true", help="hold out CT columns before fitting"
            )
    q = cmd("fit", "Train one or more matched readers on user-provided labels", "out")
    q.add_argument(
        "--train", type=Path, nargs=2, metavar=("CACHE", "LABEL"), action="append", required=True
    )
    q.add_argument("--mode", choices=(*MODES, "mixed"), default="local")
    q.add_argument("--normalize", action="store_true")
    q.add_argument("--batch", type=int, default=8)
    q.add_argument("--size", type=int, default=48, help="training patch width in 8-pixel cells")
    train_options(q)
    q = cmd(
        "predict",
        "Generate ink scores and a grayscale unfolding without optical input",
        "cache",
        "model",
        "out",
    )
    q.add_argument("--mode", choices=MODES, default="local")
    q.add_argument(
        "--transfer", action="store_true", help="permit input different from the training modes"
    )
    q.add_argument("--keep-seeds", action="store_true")
    q = cmd(
        "compare",
        "Create a local comparison PNG at identical display scales",
        "cache",
        "before",
        "after",
        "out",
    )
    q.add_argument("--labels", type=Path, help="append a separate reference column")
    q = cmd(
        "score",
        "Check scores against a separate full-size optical label",
        "cache",
        "labels",
        "after",
    )
    q.add_argument("--before", type=Path)
    score_options(q)
    q = cmd(
        "build", "Prepare, train, predict and record all hashes without test labels", "plan", "out"
    )
    q.add_argument(
        "--full", action="store_true", help="also run the wider fit, controls and mixed readers"
    )
    train_options(q)
    q = cmd("evaluate", "Verify a build and score all locked comparisons", "plan", "out")
    score_options(q)
    return parent


def run(a):
    if a.command == "convert":
        return convert(a.source, a.out, a.array)
    if a.command == "quick":
        return quick(a.source, a.out, a.mask, a.array, a.check)
    if a.command == "prepare":
        return prepare(a.source, a.out, a.mask, a.modes, a.array)
    if a.command == "fit":
        from .model import fit

        return fit(a.train, a.out, a.mode, a.normalize, a.seeds, a.steps, a.batch, a.size)
    if a.command == "predict":
        from .model import predict

        return predict(a.cache, a.model, a.out, a.mode, a.transfer, a.keep_seeds)
    if a.command == "compare":
        return compare(a.cache, a.before, a.after, a.out, a.labels)
    if a.command == "score":
        return evaluate(a.cache, a.labels, a.after, a.before, a.block, a.rounds)[0]
    if a.command == "build":
        return build(a.plan, a.out, a.full, a.steps, a.seeds)
    if a.command == "evaluate":
        return score(a.plan, a.out, a.rounds, a.block)
    raise ValueError("Unknown command")


def main():
    p = parser()
    args = p.parse_args()
    try:
        result = run(args)
    except (ValueError, KeyError, ImportError, OSError) as e:
        p.error(str(e))
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
