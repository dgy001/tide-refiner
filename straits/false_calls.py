"""Recount E1 ink under a fixed false-positive cap. Python 3.10+, standard library.

The cap is the control's false-positive count at 0.5 in each row. Use whole
histogram bins, conservatively omitting the bin that would exceed the cap.
Each row gets its own diagnostic threshold. This retrospective calculation
cannot select a threshold for a new scroll or resolve ties inside a bin.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

ASSET = 'https://github.com/dgy001/tide-refiner/releases/download/straits-research-v0.3.1/Straits-E1-20261230.zip'
SHA256 = '5ae850a35f1d4efbe7ea81efff5d6851045386bd614480038964715d2100bfcd'


def read_histograms(path):
    if path:
        raw = Path(path).read_bytes()
    else:
        with urllib.request.urlopen(ASSET, timeout=60) as response:
            raw = response.read(1_000_000)
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('E1 archive mismatch. Use the original named ZIP.')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return json.loads(z.read('Straits-E1-20261230/histograms.json'))


def pool(rows, region, arm):
    inputs = [r['ink'][region]['arms'][arm] for r in rows]
    for a in inputs:
        if (len(a['ink']) != 1024 or len(a['paper']) != 1024 or
                sum(a['ink'][512:]) != a['tp'] or sum(a['paper'][512:]) != a['fp']):
            raise ValueError('Unexpected bin counts')
    return [[sum(column) for column in zip(*(a[k] for a in inputs))]
            for k in ('ink', 'paper')]


def recount(rows, region, suffix):
    gp, gn = pool(rows, region, 'GrowPatch' + suffix)
    sp, sn = pool(rows, region, 'Straits' + suffix)
    if sum(gp) != sum(sp) or sum(gn) != sum(sn):
        raise ValueError('Mismatched pixel totals')
    baseline = sum(gp[512:])
    cap = sum(gn[512:])
    tp = fp = 0
    first_bin = 1024
    for i in range(1023, -1, -1):
        if fp + sn[i] > cap:
            break
        tp += sp[i]
        fp += sn[i]
        first_bin = i
    return (len(rows), sum(sp), sum(sn), baseline, cap, sum(sp[512:]),
            sum(sn[512:]), first_bin, tp, fp, tp - baseline)


def groups(data):
    screened = [r for r in data.values() if r['screened']]
    yield 'screened', screened
    yield 'overlap', [r for r in data.values() if not r['screened']]
    yield 'all', list(data.values())
    for scroll in sorted({v['scroll'] for v in data.values()}):
        yield 'all-' + scroll, [v for v in data.values() if v['scroll'] == scroll]
    for key in sorted({v['id'] for v in screened}):
        yield 'only-' + key, [v for v in screened if v['id'] == key]
        yield 'without-' + key, [v for v in screened if v['id'] != key]
    for k in sorted(data):
        yield k, [data[k]]


def main():
    if len(sys.argv) > 2:
        raise SystemExit('usage: python3 false_calls.py [Straits-E1-20261230.zip]')
    data = read_histograms(sys.argv[1] if len(sys.argv) == 2 else None)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('group region correction tiles ink paper GP_TP_05 GP_FP_cap Straits_TP_05 Straits_FP_05 first_bin TP_at_cap FP_at_cap TP_delta'.split())
    for group, rows in groups(data):
        for region in ('inner', 'deep'):
            for suffix in ['', 'SurfNet']:
                if suffix and not all(r['scroll'] == '0841' for r in rows):
                    continue
                writer.writerow([group, region, suffix or 'none', *recount(rows, region, suffix)])


if __name__ == '__main__':
    main()
