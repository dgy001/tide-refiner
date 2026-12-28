"""Extract the two unmodified L-BFGS-B files and license from a local SciPy sdist."""
import argparse
import hashlib
from pathlib import Path
import tarfile

SDIST = "52c4b7422442aba924d03ad4019852b08a92e64ea187b933135687bfe2747307"
FILES = {
    "lbfgsb.c": "49cdb5a7b6146e210e8e526757a5d4b5e961ea645abfb2cd4380b6c7f3ea160a",
    "lbfgsb.h": "35b8019fa0d7ac230ee7e9baf58e3849864473a5abe00bb50f9a3455295d82b8",
    "LICENSE.txt": "221e59f5e910fd7f94e44f0dac77436a11338c285c6346232e4a850a50da0e94",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path):
    for name, digest in FILES.items():
        if sha(path / name) != digest:
            raise ValueError(f"Unexpected SciPy source {name}")


def extract(archive, target):
    if sha(archive) != SDIST:
        raise ValueError("Expected scipy-1.18.1.tar.gz from PyPI")
    target.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as f:
        for name in FILES:
            folder = "" if name == "LICENSE.txt" else "scipy/optimize/src/"
            data = f.extractfile(f"scipy-1.18.1/{folder}{name}").read()
            (target / name).write_bytes(data)
    check(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    extract(args.archive, args.target)
