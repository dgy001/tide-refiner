"""A two-stage, local replication. The prediction stage never opens test labels."""

import csv
import re
from pathlib import Path

from . import __version__
from .scoring import evaluate, joint
from .surface import MODES, prepare
from .volume import digest, fresh, read_json, write_json

# Each configuration is one training input distribution and one intensity policy.
MODELS = {
    "raw": ("raw", False),
    "local": ("local", False),
    "air": ("air", False),
    "fraction": ("fraction", False),
    "shifted": ("shifted", False),
    "mixed": ("mixed", False),
    "norm_raw": ("raw", True),
    "norm_local": ("local", True),
    "norm_air": ("air", True),
}
# Multiple predictions from a single configuration share exactly the same weights.
MAPS = {k: (k, m) for k, (m, _) in MODELS.items() if m != "mixed"}
MAPS.update(
    {
        "frozen_local": ("raw", "local"),
        "frozen_air": ("raw", "air"),
        "mixed_raw": ("mixed", "raw"),
        "mixed_local": ("mixed", "local"),
        "mixed_air": ("mixed", "air"),
    }
)
PAIRS = [
    ("raw", "local"),
    ("raw", "frozen_local"),
    ("raw", "air"),
    ("raw", "frozen_air"),
    ("fraction", "local"),
    ("shifted", "local"),
    ("mixed_raw", "mixed_local"),
    ("mixed_raw", "mixed_air"),
    ("norm_raw", "norm_local"),
    ("norm_raw", "norm_air"),
    ("norm_local", "norm_air"),
]


def plan(file):
    file = Path(file)
    cfg = read_json(file)
    names = list(cfg["train"]) + list(cfg["test"])
    if (
        not cfg["train"]
        or len(set(names)) != len(names)
        or not all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", k) for k in names)
    ):
        raise ValueError("Supply disjoint, nonempty train and test groups with simple identifiers")
    if (
        len(set(cfg["primary"])) != 2
        or len(cfg["primary"]) != 2
        or not set(cfg["primary"]) <= set(cfg["test"])
    ):
        raise ValueError("Preselect two distinct primary test IDs")
    for key in names:
        record = cfg["train"].get(key) or cfg["test"][key]
        for k in ("source", "mask", "labels"):
            record[k] = file.parent / record[k]
    return cfg


def build(file, destination, full=False, steps=3200, seeds=(17, 43, 89)):
    from .model import fit, predict

    cfg = plan(file)
    root = fresh(destination)
    maps = MAPS if full else {k: MAPS[k] for k in ("raw", "local", "frozen_local")}
    selected = {k: MODELS[k] for k in dict.fromkeys(v[0] for v in maps.values())}
    seen = set()
    for name, rec in {**cfg["train"], **cfg["test"]}.items():
        print("Prepare", name, flush=True)
        meta = prepare(
            rec["source"],
            root / "cache" / name,
            rec["mask"],
            MODES[:5] if full else ("raw", "local"),
            rec.get("array"),
        )
        fingerprint = meta["sha256"]["raw.npy"]
        if fingerprint in seen:
            raise ValueError("Duplicate raw CT features across fragments")
        seen.add(fingerprint)
    train = [(root / "cache" / name, rec["labels"]) for name, rec in cfg["train"].items()]
    for model, (mode, norm) in selected.items():
        print("Fit", model, flush=True)
        fit(train, root / "models" / model, mode, norm, seeds, steps)
    scores = {}
    for name in cfg["test"]:
        for key, (model, mode) in maps.items():
            print("Predict", name, key, flush=True)
            p = root / "predictions" / name / key
            predict(
                root / "cache" / name,
                root / "models" / model,
                p,
                mode,
                allow_transfer=key.startswith("frozen_"),
                keep_seeds=True,
            )
            for f in sorted(p.iterdir()):
                scores[f.relative_to(root).as_posix()] = digest(f)
    record = {
        "version": __version__,
        "plan_sha256": digest(file),
        "profile": "full" if full else "primary",
        "train": list(cfg["train"]),
        "test": list(cfg["test"]),
        "primary": cfg["primary"],
        "models": selected,
        "maps": maps,
        "steps": steps,
        "seeds": list(seeds),
        "files": scores,
    }
    write_json(root / "predictions.json", record)
    return {"files": len(scores), "manifest_sha256": digest(root / "predictions.json")}


def score(file, destination, rounds=1500, block=512):
    cfg = plan(file)
    root = Path(destination)
    record = read_json(root / "predictions.json")
    if digest(file) != record["plan_sha256"]:
        raise ValueError("Plan changed after generating predictions")
    for name, expected in record["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to((root / "predictions").resolve()) or digest(path) != expected:
            raise ValueError("Prediction changed")
    rows = []
    records = {}
    for first, last in PAIRS:
        if first not in record["maps"] or last not in record["maps"]:
            continue
        pair = first + "__" + last
        data = {}
        boot = {}
        for name, rec in cfg["test"].items():
            directory = root / "predictions" / name
            result, samples = evaluate(
                root / "cache" / name,
                rec["labels"],
                directory / last,
                directory / first,
                block,
                rounds,
            )
            data[name] = result
            boot[name] = samples
            print(pair, name, "delta AP", round(result["delta"]["ap"], 6), flush=True)
        main = joint([data[t] for t in cfg["primary"]], [boot[t] for t in cfg["primary"]])
        records[pair] = {"fragments": data, "primary": main}
        for name in [*cfg["test"], "primary_mean"]:
            for metric in main:
                if name == "primary_mean":
                    b = main[metric]
                else:
                    b = {k: data[name][k][metric] for k in ["before", "after", "delta"]}
                    if rounds:
                        b["ci95"] = data[name]["ci95"][metric]
                lo, hi = b.get("ci95", ("", ""))
                rows.append(
                    {
                        "fragment": name,
                        "reference": first,
                        "candidate": last,
                        "metric": metric,
                        "before": b["before"],
                        "after": b["after"],
                        "delta": b["delta"],
                        "low": lo,
                        "high": hi,
                    }
                )
    tag = f"results_{block}_{rounds}"
    out = fresh(root / tag)
    write_json(out / "metrics.json", records)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    return records["raw__local"]["primary"]
