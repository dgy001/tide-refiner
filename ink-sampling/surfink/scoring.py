"""Evaluate locked scores against external optical evidence on a common grid."""

from pathlib import Path

import numpy as np

from .volume import digest, image, read_json, reduce


def from_counts(hist):
    """Counts have trailing axes (negative/positive, ascending score)."""
    neg, pos = np.moveaxis(hist[..., ::-1], -2, 0)
    fp = neg.cumsum(-1)
    tp = pos.cumsum(-1)
    positives = tp[..., -1]
    negatives = fp[..., -1]
    if np.any((positives == 0) | (negatives == 0)):
        raise ValueError("Both classes are required to score an image or a block resample")
    precision = tp / np.maximum(tp + fp, 1)
    ap = (precision * pos).sum(-1) / positives
    auc = ((tp - 0.5 * pos) * neg).sum(-1) / (positives * negatives)

    def at(cost, target):
        """Split ties linearly when the budget is inside a score group."""
        j = np.argmax(cost >= target[..., None], axis=-1)[..., None]

        def value(a):
            return np.take_along_axis(a, j, -1)[..., 0]

        def before(a):
            return np.where(j[..., 0] > 0, np.take_along_axis(a, j - 1, -1)[..., 0], 0.0)

        fraction = (target - before(cost)) / np.maximum(1.0, value(cost) - before(cost))
        return before(tp) + fraction * (value(tp) - before(tp))

    budget = 0.10 * (positives + negatives)
    return {
        "ap": ap,
        "auc": auc,
        "r05": at(fp, 0.05 * negatives) / positives,
        "p10": at(tp + fp, budget) / budget,
    }


def point(y, p):
    """Non-interpolated average precision. All score ties form a single group."""
    if p.ndim != 1 or y.shape != p.shape or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("Expected nonempty matching, finite score and label vectors")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")
    order = np.argsort(p, kind="stable")
    q = p[order]
    starts = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    positive = np.add.reduceat(y[order].astype("i"), starts)
    hist = np.stack((np.diff(np.r_[starts, len(q)]) - positive, positive))
    return {k: float(v) for k, v in from_counts(hist).items()}


def resamples(y, mask, p, block=512, rounds=1500, seed=730):
    if block % 4 or block < 4 or rounds < 1:
        raise ValueError("Block width must be a positive multiple of 4 and rounds positive")
    side = block // 4
    v, u = np.nonzero(mask)
    ids = (v // side) * ((mask.shape[1] + side - 1) // side) + (u // side)
    ids = np.unique(ids, return_inverse=True)[1]
    n = int(ids.max()) + 1
    if n < 2:
        raise ValueError("Use smaller blocks or zero rounds for a one-block crop")
    bins = 1024
    q = p[mask]
    cuts = np.quantile(q, np.arange(1, bins) / bins)
    ranks = np.searchsorted(cuts, q)
    code = (ids * 2 + y[mask].astype("i")) * bins + ranks
    h = np.bincount(code, minlength=n * 2 * bins).reshape(n, -1).astype("d")
    rng = np.random.default_rng(seed)
    parts = []
    for start in range(0, rounds, 128):
        count = min(rounds - start, 128)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=count)
        parts.append(from_counts((weights.astype("d") @ h).reshape(count, 2, bins)))
    return {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def evaluate(cache, labels, after, before=None, block=512, rounds=1500):
    """Accept a score.npy or a prediction directory. Labels are opened only here."""
    cache = Path(cache)
    info = read_json(cache / "cache.json")
    m = np.load(cache / "mask_4.npy", allow_pickle=False)
    y = reduce(image(labels, info["shape"]), 4) > 127

    def read(location):
        path = Path(location)
        if path.is_dir():
            record = read_json(path / "prediction.json")
            path = path / "score.npy"
            if (
                record["cache_sha256"] != digest(cache / "cache.json")
                or digest(path) != record["score_sha256"]
            ):
                raise ValueError("Wrong cache or changed prediction")
        p = np.load(path, allow_pickle=False)
        if p.shape != m.shape or not np.isfinite(p[m]).all():
            raise ValueError("Prediction and scoring mask disagree")
        return p

    q = read(after)
    result = {"pixels": int(m.sum()), "ink": int(y[m].sum()), "after": point(y[m], q[m])}
    samples = {}
    if before is not None:
        p = read(before)
        result["before"] = point(y[m], p[m])
        result["delta"] = {k: result["after"][k] - result["before"][k] for k in result["after"]}
        if rounds:
            a = resamples(y, m, p, block, rounds)
            b = resamples(y, m, q, block, rounds)
            samples = {k: b[k] - a[k] for k in a}
            result.update(
                block=block, rounds=rounds, ci95={k: interval(ds) for k, ds in samples.items()}
            )
    return result, samples


def joint(two, replicates):
    """Equal weight for the designated pair. Independent within-fragment resampling."""
    if len(two) != 2 or len(replicates) != 2:
        raise ValueError("Expected two fragments")
    keys = two[0]["delta"]
    out = {
        k: {arm: float(np.mean([v[arm][k] for v in two])) for arm in ("before", "after", "delta")}
        for k in keys
    }
    if all(replicates):
        perm = np.random.default_rng(1923).permutation(len(replicates[0]["ap"]))
        for k in keys:
            out[k]["ci95"] = interval((replicates[0][k] + replicates[1][k][perm]) * 0.5)
    return out
