"""Item 194b: ONE set of beams drawn at random and kept for every sample (experiments_md 20261003_05 §5). CPU, Waymo TRAIN, source labels only, no AP.

    python analysis/item194_fixed_rows.py choose <frames> <out.json>     the set, by the rule below
    python analysis/item194_fixed_rows.py check <frames> <out.json>      the config's data path: every kept point lies on a chosen beam, all of them are used

Rule, fixed before any AP. Draw i (i = 0, 1, 2, ...) is `waymo_rings.random_rows` with default_rng(i) on the calibrations' median inclinations, the draw item 194's row makes
anew for every sample. Taken is the FIRST draw that keeps that row's density: its points per frame within 3 %, and its mean points and mean beams on a Car training box at
10-20, 20-30, 30-40 and 40-50 m within TOL of the expectation over all draws (each beam weighted by its keep probability). TOL is 10 %, and 15 % then 20 % if no draw of 200,000 passes.
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from item194_random_rows_check import LATTICE, load_cfg  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets.waymo import waymo_rings as W  # noqa: E402
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

FIXED = 'cfgs/da-ieee-access-analysis/item194/centerpoint-item194-w2n-fixedrows.yaml'
DIST, TOLS, DRAWS = [(10, 20), (20, 30), (30, 40), (40, 50)], (0.10, 0.15, 0.20), 200000


def open_set(path):
    c = load_cfg(path)
    return c, build_dataloader(dataset_cfg=c.DATA_CONFIG, class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0, logger=common_utils.create_logger(), training=True, model_ontology=c.get('ONTOLOGY'))[0]


def summary(rows, per_frame, pts, dist):
    """Points per frame, then mean points and mean beams per car and distance, for rows weighted by `rows` (0/1 for a set, probabilities for the expectation)."""
    a, b = pts @ rows, (pts > 0) @ rows
    return np.array([per_frame @ rows] + [v[(dist >= lo) & (dist < hi)].mean() for v in (a, b) for lo, hi in DIST])


def first_match(inc, spacing, per_frame, pts, dist, draws=DRAWS):
    """(draw number, its rows, tolerance, its statistics, the expectation)."""
    want = summary(W.row_keep_probability(inc, spacing), per_frame, pts, dist)
    bins = [(dist >= lo) & (dist < hi) for lo, hi in DIST]; M = np.stack([per_frame] + [v[m].mean(0) for v in (pts, (pts > 0).astype(float)) for m in bins]); off = np.zeros(draws)  # the statistics are linear in the rows
    for i in range(draws):
        rng = np.random.default_rng(i); off_i = np.abs(M[:, W.random_rows(inc, spacing, rng.random(), rng)].sum(1) / want - 1); off[i] = np.inf if off_i[0] > 0.03 else off_i[1:].max()
        if off[i] <= TOLS[0]:
            break
    for tol in TOLS:
        ok = np.flatnonzero(off[:i + 1] <= tol)
        if len(ok):
            rng = np.random.default_rng(int(ok[0])); rows = W.random_rows(inc, spacing, rng.random(), rng)
            return int(ok[0]), rows, tol, M[:, rows].sum(1), want
    raise SystemExit('no draw within %.0f %%' % (100 * TOLS[-1]))


def choose(n, out):
    c, ds = open_set(LATTICE); rp = c.DATA_CONFIG.RING_PATTERN; calib = pickle.load(open(rp.TOP_CALIB, 'rb')); rng = np.random.default_rng(194)
    inc = np.median([np.sort(np.asarray(v['inclinations']))[::-1] for v in calib.values() if len(v['inclinations']) == 64], axis=0); per_frame = np.zeros(64); pts, dist = [], []
    idx = list(range(0, len(ds.infos), max(1, len(ds.infos) // n)))[:n]
    for i in idx:
        info = ds.infos[i]; seq = info['point_cloud']['lidar_sequence']; raw, cnt = ds._raw_frame(info), np.asarray(info['num_points_of_each_lidar']).astype(int); top = raw[:cnt[0]]
        beam, col, _, d, _ = W.top_beam_ids(top[:, :3], calib[seq]['extrinsic'], calib[seq]['inclinations']); assert len(d) == 64
        keep = W._azimuth_bins(beam, col, np.ones(len(beam), bool), rp.AZ_RES_DEG, rng.random(), W.W_TOP) & (top[:, 5] == -1)
        per_frame += np.bincount(beam[keep], minlength=64); an = info['annos']; box = np.asarray(an['gt_boxes_lidar'])[np.asarray(an['name']) == 'Vehicle'][:, :7].astype(np.float32)
        if len(box):
            full = roiaware_pool3d_utils.points_in_boxes_cpu(top[:, :3].astype(np.float32), box) > 0; seen = (full & (top[:, 5] == -1)).sum(1) > 0
            pts += [np.bincount(beam[m & keep], minlength=64) for m in full[seen]]; dist += np.hypot(box[seen, 0], box[seen, 1]).tolist()
    per_frame /= len(idx); pts, dist = np.array(pts, float), np.array(dist)
    i, rows, tol, got, want = first_match(inc, rp.SPACING_DEG, per_frame, pts, dist)
    rng = np.random.default_rng(1); rnd = [W.random_rows(inc, rp.SPACING_DEG, rng.random(), rng) for _ in range(200)]; empty = lambda r: [float((pts[(dist >= lo) & (dist < hi)][:, r].sum(1) == 0).mean()) for lo, hi in DIST + [(0, 75)]]  # noqa: E731
    gaps = -np.diff(np.degrees(inc[rows])); names = ['points per frame'] + ['%s on a car at %d-%d m' % (v, lo, hi) for v in ('points', 'beams') for lo, hi in DIST]
    print('draw %d, tolerance %.0f %%: %d beams %s' % (i, 100 * tol, len(rows), rows.tolist())); print('elevations', np.round(np.degrees(inc[rows]), 2).tolist()); print('gaps', np.round(gaps, 2).tolist())
    for a, g, w in zip(names, got, want):
        print('   %-26s %9.2f, expected over all draws %9.2f (%.3f)' % (a, g, w, g / w))
    e, r = empty(rows), np.array([empty(x) for x in rnd]); print('cars without a point at 10-20 / 20-30 / 30-40 / 40-50 / 0-75 m: this set %s, a redrawn set, mean %s, 10-90 %% of sets %s to %s'
                                                                 % tuple(np.round(v, 3).tolist() for v in (e, r.mean(0), np.percentile(r, 10, 0), np.percentile(r, 90, 0))))
    json.dump(dict(draw=i, tol=tol, rows=rows.tolist(), gaps=gaps.tolist(), got=got.tolist(), want=want.tolist(), names=names, empty=e, empty_redrawn=r.mean(0).tolist(), frames=len(idx), cars=len(dist)), open(out, 'w'), indent=1)


def check(n, out):
    c, ds = open_set(FIXED); rp = c.DATA_CONFIG.RING_PATTERN; calib = pickle.load(open(rp.TOP_CALIB, 'rb')); used, num = np.zeros(64, bool), []
    for j, i in enumerate(range(0, len(ds.infos), max(1, len(ds.infos) // n))):
        info = ds.infos[i]; seq = info['point_cloud']['lidar_sequence']; raw, cnt = ds._raw_frame(info), np.asarray(info['num_points_of_each_lidar']).astype(int); top = raw[:cnt[0]]
        beam = W.top_beam_ids(top[:, :3], calib[seq]['extrinsic'], calib[seq]['inclinations'])[0]; p = W.ring_pattern_points(raw, cnt, calib[seq], rp, rng=np.random.RandomState(j)); at = {x.tobytes(): b for x, b in zip(top[:, :3], beam)}
        b = np.array([at[x.tobytes()] for x in p[:, :3].astype(top.dtype)]); assert set(b) <= set(rp.KEPT_ROWS), 'frame %d: a point of another beam' % i; used[b] = True; num.append(len(p))
    assert set(np.flatnonzero(used)) == set(rp.KEPT_ROWS); print('check: %d frames, every point on the %d chosen beams, all used, points per frame %.0f -> ALL PASS' % (len(num), len(rp.KEPT_ROWS), np.mean(num))); json.dump(dict(frames=len(num), points=float(np.mean(num))), open(out, 'w'))


if __name__ == '__main__':
    dict(choose=choose, check=check)[sys.argv[1]](int(sys.argv[2]), sys.argv[3])
