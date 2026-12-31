"""Item 173 (experiments_md 20261003_05 §5 item 173): height SIZE of our N->K boxes, and the errors of their top and bottom, by range.

The user, 2026-12-31: accumulation with changing pitch may spread a car's points vertically, so look at the error of the box height.
Reads what item173_errors.py and item176_pl_errors.py stored. ANALYSIS: KITTI val labels are read to explain a result.

    python3 analysis/item173_height.py OUT          # OUT/height.json, table on stdout

Cars of the metric (moderate) with a detection at BEV IoU >= 0.3, as in item 175's residuals. Test: tests/test_item173_height.py.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (TOOLS, TOOLS / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SETS = [('/home/koyama/data/item173/errors', 'N2K_DTSRECIPE', ['our_start', 'our_666', 'our_667', 'dts_start', 'dts_666', 'dts_667']),
        ('/home/koyama/data/item176', 'N2K', ['S0', 'T', 'PL', 'PL2', 'O'])]
EDGES = [0, 10, 20, 30, 40, 80]


def errors(db, gb):
    """(size, centre, top, bottom) errors in height of matched boxes (x, y, z, l, w, h, yaw), metres, detection minus label."""
    dh, dz = db[:, 5] - gb[:, 5], db[:, 2] - gb[:, 2]
    return np.stack([dh, dz, dz + dh / 2, dz - dh / 2], 1)


def collect(vs, clean):
    rows = []
    for g, d, gb, db, gp, dp, iou in vs:
        valid = np.array(clean(g, d, 0, 1)[1])[:len(gb)] == 0
        for j in np.flatnonzero(valid):
            if len(db) and iou[:, j].max() >= 0.3:
                i = iou[:, j].argmax()
                rows.append((np.hypot(gb[j, 0], gb[j, 1]), gb[j, 5], *errors(db[i:i + 1], gb[j:j + 1])[0]))
    return np.array(rows)


def main():
    import item176_pl_errors as m176
    out, res = Path(sys.argv[1]), {}
    out.mkdir(parents=True, exist_ok=True)
    print('median error in cm, detection - label: height size | centre | top | bottom')
    for folder, pair, rows in SETS:
        m176._init(pair, folder)
        for row in rows:
            a = collect(m176.views(pair, row), m176.m175._G['official'].clean_data)
            res['%s/%s' % (pair, row)] = a.tolist()
            fmt = lambda m: '%+5.1f %+5.1f %+5.1f %+5.1f' % tuple(100 * np.median(a[m][:, 2:], 0)) if m.sum() >= 30 else '-'
            print('%-14s %-9s n %5d  all: %s' % (pair, row, len(a), fmt(np.ones(len(a), bool))), flush=True)
            for lo, hi in zip(EDGES, EDGES[1:]):
                m = (a[:, 0] >= lo) & (a[:, 0] < hi)
                print('      %2d-%2d m  n %5d  %s' % (lo, hi, m.sum(), fmt(m)), flush=True)
    json.dump(res, open(out / 'height.json', 'w'))


if __name__ == '__main__':
    main()
