"""Aligned geometric cuts through the two native triangles per complete cell.

Only used for review. The solver's exact integer audit decides contact status.
"""
import csv
from pathlib import Path

import numpy as np

# Native face IDs 2 and 3 use the top-right to bottom-left diagonal.
OFFSETS = np.array([[[0, 0], [0, 1], [1, 0]], [[0, 1], [1, 1], [1, 0]]])


def groups(path: Path):
    """Key original contact components by their first material address."""
    if not path.is_file():
        return {}
    links = {}
    events = []

    def root(key):
        links.setdefault(key, key)
        while key != links[key]:
            links[key] = links[links[key]]
            key = links[key]
        return key

    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["state"] == "added" or row["kind"] != "interior":
                continue
            pair = tuple((int(row["row"+i]), int(row["col"+i]), int(row["face"+i])) for i in "12")
            vertices = [(r+int(dr), c+int(dc)) for r, c, side in pair for dr, dc in OFFSETS[side-2]]
            roots = [root(v) for v in vertices]
            first = min(roots)
            for v in roots:
                links[v] = first
            events.append((first, row["state"], pair))
    result = {}
    for first, state, pair in events:
        result.setdefault(root(first), []).append((state, pair))
    return result


def corners(grid, triangle):
    r, c, side = triangle
    rows, cols = (OFFSETS[side-2] + (r, c)).T
    return grid[rows, cols].astype(float)


def unit(x):
    length = np.linalg.norm(x)
    if length < 1.e-12:
        raise ValueError("Undefined cut direction")
    return x / length


def normal(tri):
    return unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))


def cut(tri, origin, direction):
    """Return section segments with a half-open convention at vertices."""
    d = (tri - origin) @ direction
    positive = d > 0
    i, j = np.nonzero(positive != np.roll(positive, -1, axis=1))
    k = (j + 1) % 3
    t = d[i, j] / (d[i, j] - d[i, k])
    return (tri[i, j] + t[:, None] * (tri[i, k] - tri[i, j])).reshape(-1, 2, 3)


def crossing(a, b):
    """Choose a plane perpendicular to the common line, at the overlap midpoint."""
    na, nb = normal(a), normal(b)
    axis = unit(np.cross(na, nb))
    left = cut(a[None], b[0], nb)
    right = cut(b[None], a[0], na)
    if not len(left) or not len(right):
        raise ValueError("No transverse chord")
    p = left[0, 0]
    one, two = ((line[0] - p) @ axis for line in (left, right))
    lo, hi = max(one.min(), two.min()), min(one.max(), two.max())
    if hi <= lo:
        raise ValueError("Chords do not overlap")
    return hi - lo, (p + axis * ((lo + hi)/2), axis, np.stack((np.cross(axis, na), na), 1))


def frame(grid, cell, events=()):
    # Prefer a surviving contact. Use the longest transverse chord within that class.
    best = None
    for state, pair in events:
        try:
            length, result = crossing(*(corners(grid, face) for face in pair))
        except ValueError:
            continue
        key = (state == "remains", length)
        if best is None or key > best[0]:
            best = key, result, pair
    if best:
        return best[1], best[2]
    r, c = cell
    xyz = grid[r, c].astype(float)
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        i, j = r+dr, c+dc
        if 0 <= i < len(grid) and 0 <= j < grid.shape[1] and grid[i, j, 0] >= 0:
            delta = grid[i, j] - xyz
            if np.linalg.norm(delta) > 1.e-6:
                h = unit(delta)
                axis = unit(np.cross(h, np.eye(3)[np.abs(h).argmin()]))
                return (xyz, axis, np.stack((h, np.cross(axis, h)), 1)), None
    return (xyz, np.array([0., 0., 1.]), np.eye(3)[:, :2]), None


def lines(grid, plane, radius=55.):
    """Stream complete quads in strips, culling only outside the visible rectangle."""
    origin, axis, basis = plane
    result = []
    for start in range(0, grid.shape[0]-1, 128):
        chunk = grid[start:start+129]
        ok = chunk[..., 0] >= 0
        r, c = np.nonzero(ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:])
        if not len(r):
            continue
        tri = chunk[r[:, None, None] + OFFSETS[:, :, 0],
                    c[:, None, None] + OFFSETS[:, :, 1]].reshape(-1, 3, 3).astype(float)
        line = (cut(tri, origin, axis) - origin) @ basis
        keep = ((line.max(1) >= -radius) & (line.min(1) <= radius)).all(1)
        result.extend(line[keep])
    return np.asarray(result).reshape(-1, 2, 2)


def target_frame(grid, cell, target):
    """Place the marked target at the cut centre and its original vertex on the vertical axis."""
    centre = np.asarray(target, dtype=np.float64)
    delta = centre - grid[cell]
    if np.linalg.norm(delta) < 1.e-8:
        _, axis, basis = frame(grid, cell)[0]
        return centre, axis, basis
    up = unit(delta)
    r, c = cell
    preferred = []
    for i, j in ((r, c+1), (r, c-1), (r+1, c), (r-1, c)):
        if 0 <= i < len(grid) and 0 <= j < grid.shape[1] and grid[i, j, 0] >= 0:
            preferred.append(grid[i, j].astype(float) - grid[cell])
    for direction in [*preferred, *np.eye(3)]:
        horizontal = direction - direction.dot(up) * up
        if np.linalg.norm(horizontal) > 1.e-5:
            across = unit(horizontal)
            return centre, unit(np.cross(across, up)), np.stack((across, up), 1)
    raise ValueError("Cannot orient the mark section")


def response_cut(mark, pages, plane, side=440):
    """Nearest-neighbour display of already recorded M7 pages. Unknown samples stay at -1."""
    import hashlib
    import numcodecs
    from audit import read, sha
    from session import require

    root = Path(mark["m7"])
    require(sha(root / ".zarray") == mark["layout"] and sha(root.parent / "meta.json") == mark["frame"],
            "M7 frame changed")
    meta = read(root / ".zarray")
    codec = meta.get("compressor")
    require(not codec or codec.get("id") in ("blosc", "zstd", "gzip", "zlib"), "Unexpected M7 codec")
    decode = numcodecs.get_codec(codec).decode if codec else bytes
    chunks = np.asarray(meta["chunks"], dtype=np.int64)
    require(chunks.shape == (3,) and (chunks > 0).all() and (chunks <= 1024).all()
            and chunks.prod() <= 2**26, "Invalid M7 chunks")
    separator = meta.get("dimension_separator", ".")
    require(separator in (".", "/"), "Unexpected page separator")
    origin, _, basis = plane
    span = ((np.arange(side) + .5) / side - .5) * 110
    xyz = origin + span[None, :, None] * basis[:, 0] - span[:, None, None] * basis[:, 1]
    index = np.floor(xyz[..., ::-1] + .5).astype(np.int64).reshape(-1, 3)
    result = np.full(len(index), -1, np.int8)
    ok = ((index >= 0) & (index < meta["shape"])).all(1)
    cells = index[ok] // chunks
    if len(cells):
        codes = np.ravel_multi_index(cells.T, (np.asarray(meta["shape"]) + chunks - 1) // chunks)
        loc = np.flatnonzero(ok)
        for code in np.unique(codes):
            used = loc[codes == code]
            key = separator.join(map(str, index[used[0]] // chunks))
            if not pages.get(key):
                continue
            path = (root / key).resolve()
            require(path.is_relative_to(root), "Invalid page path")
            payload = path.read_bytes()
            require(hashlib.sha256(payload).hexdigest() == pages[key], "Changed M7 page")
            page = np.frombuffer(decode(payload), np.uint8).reshape(tuple(chunks))
            result[used] = page[tuple((index[used] % chunks).T)] != 0
    return result.reshape((side, side))
