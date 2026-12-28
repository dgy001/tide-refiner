"""Check identities and reported denominators in aggregate tables only."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def check(test, what):
    if not test:
        raise ValueError(what)

a = rows("charts_summary.csv")
d = {(r["group"], r["method"]): r for r in a}
check(len(d) == len(a) == 24, "expected 8 policies in 3 groups")
for (g, method), r in d.items():
    old, new, removed, left = (int(r[k]) for k in ("old_pairs", "added_pairs", "removed_pairs", "residual_pairs"))
    check(old + new - removed == left, (g, method, "pair identity"))
    if g == "all":
        for k in list(r)[2:]:
            check(int(r[k]) == sum(int(d[h, method][k]) for h in ("MANBp", "0172")), (method, k))
for group, n, kept in [("MANBp", 8, 37195), ("0172", 64, 59953), ("all", 72, 97148)]:
    r = d[group, "First"]
    check([int(r[k]) for k in ("charts", "added_pairs", "snap_exact_vertices")] == [n, 0, kept], group)
check(int(d["all", "Snap"]["added_pairs"]) == 2216, "direct proposal count")
check(int(d["all", "First"]["residual_pairs"]) == 3454, "residual count")
points = {r["policy"]: r for r in rows("points_summary.csv")}
for name, kept, lost in [("Drop", 91, 27), ("GuardFirst", 104, 34)]:
    keys = ("events", "stock_gt3", "retained_gt3", "loss3")
    check([int(points[name][k]) for k in keys] == [203, 105, kept, lost], name)
print("Aggregate checks passed across 72 grids and 203 point requests.")
