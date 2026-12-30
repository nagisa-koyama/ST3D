"""How far apart in height is the ground of the frames that nuScenes' accumulation stacks? Label-free, source TRAIN clouds only
(experiments_md 20261003_05 §5 item 177).

Why: nuScenes' localization is 2D in the x-y plane, so its ego poses hold z = 0, and the loader stacks earlier frames with them.
On a grade the earlier frames then land above or below the anchor's road. The N -> K detectors trained on the accumulation place
KITTI's cars 7 cm too high (20261108_06 §5.2), the single-frame ones -2 to +4 cm. If the stacked ground is displaced to one
side, or thickened, re-registering the frames before stacking (idea 17 of 20261230_03) has something to correct.

Per anchor (keyframes, a fixed stride per platform) and per stacked frame k at the method's depth (Boston 22, Singapore 17
frames, the anchor included): both clouds in the anchor's sensor frame through the stored transform, ego returns removed as the
loader does. Flat cells: 0.5 m BEV cells, 4-30 m, at least 2 returns, height range <= 0.10 m, median within 0.25 m of the
anchor's fitted ground plane (the plane is only used to leave out roofs and kerb-side objects; an earlier frame's cell may be
0.6 m off it). dz_k = median over the cells flat in both clouds of (earlier - anchor); at least 20 common cells.
Per anchor: signed mean of dz over its frames, mean |dz|, and the thickness (p90 - p10) of the stacked returns around each
cell's anchor height, against the anchor alone.

READING, fixed before any number: "something to correct" if, on either platform, |median over anchors of the signed mean| >=
0.03 m, or the median thickness of the stack exceeds the anchor's by >= 0.05 m. Otherwise the ground gives idea 17 no support.

    python analysis/item177_sweep_ground.py --out /home/koyama/data/item177 [--frames 400] [--procs 6]
"""
import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ground_tilt import fit_plane, lowest_per_cell  # noqa: E402

ROOT = Path('/home/koyama/code/ST3D/data/nuscenes/v1.0-trainval')
DEPTH = {'n008': 22, 'n015': 17}
CELL, RMIN, RMAX, FLAT, NEAR, NEAR_EARLIER, MIN_COMMON = 0.5, 4.0, 30.0, 0.10, 0.25, 0.60, 20
INFOS = []


def read(path):
    p = np.fromfile(ROOT / path, dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    return p[~((np.abs(p[:, 0]) < 1.5) & (np.abs(p[:, 1]) < 1.5))]


def cell_keys(p):
    ij = np.floor(p[:, :2] / CELL).astype(np.int64)
    return (ij[:, 0] + 100000) * 1000000 + (ij[:, 1] + 100000)


def flat_cells(p, plane, near):
    """{key: median z} of the flat ground cells of one cloud, as two sorted arrays."""
    r = np.hypot(p[:, 0], p[:, 1])
    p = p[(r >= RMIN) & (r <= RMAX)]
    d = p[:, 2] - (plane[0] * p[:, 0] + plane[1] * p[:, 1] + plane[2])
    p = p[np.abs(d) <= near + FLAT]
    if len(p) == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    k = cell_keys(p)
    o = np.lexsort((p[:, 2], k))
    k, z = k[o], p[o, 2]
    s = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    n = np.diff(np.r_[s, len(k)])
    med = 0.5 * (z[s + (n - 1) // 2] + z[s + n // 2])
    ok = (n >= 2) & (z[s + n - 1] - z[s] <= FLAT)
    # the cell's distance from the plane is judged at the cell's centre
    cx = ((k[s] // 1000000) - 100000 + 0.5) * CELL
    cy = ((k[s] % 1000000) - 100000 + 0.5) * CELL
    ok &= np.abs(med - (plane[0] * cx + plane[1] * cy + plane[2])) <= near
    return k[s][ok], med[ok]


def one(i):
    info = INFOS[i]
    plat = info['lidar_path'].split('/')[-1][:4]
    a = read(info['lidar_path'])
    plane = fit_plane(lowest_per_cell(a))
    if plane is None:
        return None
    plane = plane[0] if isinstance(plane, tuple) else plane
    ka, za = flat_cells(a, plane, NEAR)
    if len(ka) < MIN_COMMON:
        return None
    rows, resid, seen = [], [], {info['lidar_path']}
    single = around(a, ka, za)
    for s in info['sweeps'][:DEPTH[plat] - 1]:
        if s['transform_matrix'] is None or s['lidar_path'] in seen:
            continue
        seen.add(s['lidar_path'])
        q = read(s['lidar_path'])
        T = np.asarray(s['transform_matrix'], np.float64)
        q = q @ T[:3, :3].T + T[:3, 3]
        kq, zq = flat_cells(q, plane, NEAR_EARLIER)
        common, ia, iq = np.intersect1d(ka, kq, assume_unique=True, return_indices=True)
        resid.append(around(q, ka, za))
        if len(common) < MIN_COMMON:
            continue
        d = zq[iq] - za[ia]
        x = ((common // 1000000) - 100000 + 0.5) * CELL
        y = ((common % 1000000) - 100000 + 0.5) * CELL
        ahead = y * np.sign(-T[1, 3] if T[1, 3] else 1.0) > 0   # LIDAR_TOP y is forward; the earlier frame lies behind
        rows.append((float(s['time_lag']), float(np.hypot(T[0, 3], T[1, 3])), float(np.median(d)), len(d),
                     float(np.median(d[ahead])) if ahead.sum() >= 10 else np.nan,
                     float(np.median(d[~ahead])) if (~ahead).sum() >= 10 else np.nan))
    if not rows:
        return None
    st = np.concatenate([single] + resid)
    return dict(platform=plat, rows=rows, thick_single=spread(single), thick_stack=spread(st),
                stack_median=float(np.median(st)))


def around(p, k, z):
    """Heights of a cloud's returns above the anchor's height of their cell, for the anchor's flat cells, within 0.6 m."""
    kp = cell_keys(p)
    j = np.searchsorted(k, kp)
    j[j == len(k)] = 0
    m = k[j] == kp
    d = p[m, 2] - z[j[m]]
    return d[np.abs(d) <= NEAR_EARLIER]


def spread(d):
    return float(np.percentile(d, 90) - np.percentile(d, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=400)
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    global INFOS
    infos = pickle.load(open(ROOT / 'nuscenes_infos_200sweeps_train.pkl', 'rb'))
    pick = []
    for p in DEPTH:
        idx = [i for i, f in enumerate(infos) if f['lidar_path'].split('/')[-1][:4] == p]
        pick += [idx[j] for j in np.linspace(0, len(idx) - 1, a.frames).astype(int)]
    INFOS = [dict(lidar_path=infos[i]['lidar_path'], sweeps=infos[i]['sweeps'][:max(DEPTH.values())]) for i in pick]
    del infos
    with Pool(a.procs) as pool:
        res = pool.map(one, range(len(INFOS)), chunksize=4)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    keep = [r for r in res if r]
    json.dump(keep, open(out / 'sweep_ground.json', 'w'))
    q = lambda v: ' '.join('%+.3f' % x for x in np.nanpercentile(v, [5, 25, 50, 75, 95]))
    for p in DEPTH:
        R = [r for r in keep if r['platform'] == p]
        sm = np.array([np.mean([x[2] for x in r['rows']]) for r in R])
        ab = np.array([np.mean(np.abs([x[2] for x in r['rows']])) for r in R])
        print('== %s: %d of %d anchors, frames per anchor (median) %d' % (p, len(R), a.frames, np.median([len(r['rows']) for r in R])))
        print('signed mean dz per anchor, 5/25/50/75/95 %%: %s' % q(sm))
        print('mean |dz| per anchor:                      %s' % q(ab))
        print('median height of the stacked returns:      %s' % q([r['stack_median'] for r in R]))
        print('ground thickness p90-p10, anchor alone:    %s' % q([r['thick_single'] for r in R]))
        print('ground thickness p90-p10, stacked:         %s' % q([r['thick_stack'] for r in R]))
        X = np.array([x for r in R for x in r['rows']])
        for lo, hi in ((0, 1), (1, 5), (5, 10), (10, 20), (20, 60)):
            m = (X[:, 1] >= lo) & (X[:, 1] < hi)
            if m.sum() >= 30:
                print('  moved %2d-%2d m: n %5d  dz %s | ahead %+.3f behind %+.3f (medians)' % (
                    lo, hi, m.sum(), q(X[m, 2]), np.nanmedian(X[m, 4]), np.nanmedian(X[m, 5])))
        c1 = abs(np.median(sm)) >= 0.03
        c2 = np.median([r['thick_stack'] - r['thick_single'] for r in R]) >= 0.05
        print('READING %s: signed offset >= 0.03 m: %s; thickness +0.05 m: %s' % (p, c1, c2))


if __name__ == '__main__':
    main()
