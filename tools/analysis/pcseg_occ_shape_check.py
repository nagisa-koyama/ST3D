"""How much does the shape-only teacher lose by not reading point labels? (experiments_md 20261211_03 §3)

The same frames rebuilt by pcseg/multitask/occ_shape.py ON pcocc's grid and compared with pcocc's v1 G64, which reads
the Pandar64 point labels: voxels occupied in both, only here, only there, and the PandaSet classes of the points behind
the difference. TRAIN sequences only: the point labels read here are the source's, and nothing is chosen from them.

  python3 analysis/pcseg_occ_shape_check.py --seqs 015 ... --out <json>"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pcocc import EMPTY                                                          # noqa: E402
from pcocc.grid import PANDASET_GRID, cone_voxels                                # noqa: E402
from pcocc.movers import RAW_MOVABLE                                             # noqa: E402
from pcocc.scans import PANDAR64, sensor_origins, stale_frames                   # noqa: E402
from pcseg.multitask import occ_shape as S                                       # noqa: E402

ROOT = '/home/koyama/data/pandaset/dataset'
V1 = '/home/koyama/data/pcocc/pandaset_occ/v1'
GROUPS = {'reflection': (4,), 'smoke, exhaust, spray': (1, 2, 3), 'movable': RAW_MOVABLE}
PEDESTRIAN = (30, 31)


def raw_labels(seq, frames):
    out = []
    for f in frames:
        d = pd.read_pickle(os.path.join(ROOT, seq, 'lidar', '%02d.pkl.gz' % f))['d'].to_numpy()
        c = pd.read_pickle(os.path.join(ROOT, seq, 'annotations', 'semseg', '%02d.pkl.gz' % f))['class'].to_numpy()
        out.append(c[d == PANDAR64])
    return np.concatenate(out)


def check(seq, frames, origin, stale):
    sh = S.SequenceShape(ROOT, seq, PANDAR64, origin, stale, grid=PANDASET_GRID)
    raw = raw_labels(seq, range(80))
    assert len(raw) == len(sh.scans)
    n = {'both': 0, 'only_shape': 0, 'only_v1': 0, 'free_state_differs': 0, 'known': 0, 'cone_both': 0,
         'cone_only_shape': 0, 'cone_only_v1': 0}
    by = {k: 0 for k in list(GROUPS) + ['pedestrian', 'other']}
    cone = np.broadcast_to(cone_voxels(PANDASET_GRID)[:, :, None], PANDASET_GRID.shape)
    for t in frames:
        state = sh.frame(t)
        with np.load(os.path.join(V1, seq, '%02d.npz' % t)) as z:
            v1, unk = z['g64_label'] != EMPTY, z['g64_unknown']
        occ = state == S.OCCUPIED
        extra = occ & ~v1
        for k, m in (('both', occ & v1), ('only_shape', extra), ('only_v1', v1 & ~occ)):
            n[k] += int(m.sum())
            n['cone_' + k] += int((m & cone).sum())
        n['known'] += int((~unk).sum())
        n['free_state_differs'] += int((((state == S.UNKNOWN) != unk) & ~occ & ~v1).sum())
        xyz, row = sh.occupying(t)
        ijk, ins = PANDASET_GRID.index(xyz)
        ijk, r = ijk[ins], raw[row[ins]]
        hit = extra[tuple(ijk.T)]
        flat, r = PANDASET_GRID.flat(ijk[hit]), r[hit]
        left = set(np.unique(flat).tolist())
        for k, c in list(GROUPS.items()) + [('pedestrian', PEDESTRIAN)]:
            v = set(np.unique(flat[np.isin(r, c)]).tolist())
            by[k] += len(v)
            left -= v
        by['other'] += len(left)
    return dict(n, extra_by_class=by, shell=sh.stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seqs', nargs='+', required=True)
    p.add_argument('--frames', nargs='+', type=int, default=[10, 30, 50, 70])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    origin, stale, res = sensor_origins()[PANDAR64], stale_frames(), {}
    for s in a.seqs:
        res[s] = r = check(s, a.frames, origin, stale)
        u = r['both'] + r['only_shape'] + r['only_v1']
        print('%s: IoU with v1 G64 %.4f; only here %.2f %%, only v1 %.2f %% of the union; in the cone %.2f / %.2f %%; '
              'extra voxels by class %s; free / unknown differs on %.3f %% of the known' % (
                  s, r['both'] / u, 100 * r['only_shape'] / u, 100 * r['only_v1'] / u,
                  *(100 * r['cone_' + k] / max(1, r['cone_both'] + r['cone_only_shape'] + r['cone_only_v1'])
                    for k in ('only_shape', 'only_v1')), r['extra_by_class'],
                  100 * r['free_state_differs'] / r['known']), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
