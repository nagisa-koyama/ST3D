"""Item 183 (experiments_md 20261003_05 §5): do the target's own laser firings tell true car boxes from false ones better than the detector does?

ANALYSIS ONLY, nuScenes->Waymo: Waymo val labels FIT the re-scoring below, so its result is an upper bound of the information and never a method.
CPU, saved predictions of the paper's N->W teacher (ACC) and student (ST), no inference.

Every firing of Waymo's TOP grid whose ray crosses a predicted box is a hit, no return, seen beyond the box, stopped in front of it, or other
(item182c_far_car_rays.classify). A solid car lets few rays through its body. Three re-scorings of the same boxes, fitted on one half of the segments
and applied to the other (both ways), predict whether a box is true at BEV IoU 0.7:
    B0 score, range       B1 B0 + box size, view, points in the box       R B1 + the shares of the firings
AP(R) - AP(B1) is what the rays add.

    python3 analysis/item183_ray_evidence.py OUT_DIR [--workers 7] [--stride 4]
"""
import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import item182c_far_car_rays as C  # noqa: E402

NAMES = ['score', 'range', 'l', 'w', 'h', 'view', 'npts', 'n_ray', 'occ', 'hit', 'none', 'behind', 'near', 'body_n', 'body_hit', 'body_none', 'body_behind',
         'body_near', 'depth_mean', 'depth_std', 'low_hit', 'high_hit']
SETS = {'B0': NAMES[:2], 'B1': NAMES[:7], 'R': NAMES}
DET = {('ACC', 666): 'i101_T_s666_29354_none', ('ACC', 667): 'i101_T_s667_38469_none', ('ST', 666): None, ('ST', 667): None}
CUT = 0.1
G = {}


def ray_features(az, d, rng, xyz, box):
    """15 values from the firings that cross the box; shares are over the firings that nothing in front of the box stops, nan if there are none."""
    dist = np.hypot(box[0], box[1]); half = min(np.pi, np.hypot(box[3], box[4]) / 2 / max(dist, 1.0) * 1.2)
    da = np.mod(az - np.arctan2(box[1], box[0]) + np.pi, 2 * np.pi) - np.pi; r, c = np.nonzero(np.abs(da) <= half)
    ok, lo, hi = C.ray_box(d[r, c], box); r, c, lo, hi = r[ok], c[ok], lo[ok], hi[ok]
    out = np.full(15, np.nan); out[0] = out[6] = 0
    if not len(r):
        return out
    q = rng[r, c]; k = C.classify(q, C.inside(np.nan_to_num(xyz[r, c], nan=1e6), box), lo, hi); h = np.clip((d[r, c, 2] * lo - (box[2] - box[5] / 2)) / box[5], 0, 1)
    a = da[r, c]; a = (a - a.min()) / max(np.ptp(a), 1e-9); f = k != C.OCC; body = f & (h >= 0.2) & (h <= 0.6) & (a >= 0.2) & (a <= 0.8); hit = k == C.HIT
    out[0] = f.sum(); out[1] = 1 - f.mean(); out[6] = body.sum()
    if f.any():
        out[2:6] = [(k[f] == j).mean() for j in (C.HIT, C.NONE, C.BEHIND, C.NEAR)]
    if body.any():
        out[7:11] = [(k[body] == j).mean() for j in (C.HIT, C.NONE, C.BEHIND, C.NEAR)]
    if hit.any():
        z = (q[hit] - lo[hit]) / np.maximum(hi[hit] - lo[hit], 1e-6); out[11:13] = z.mean(), z.std()
    for i, m in ((13, f & (h < 0.2)), (14, f & (h > 0.6))):
        if m.any():
            out[i] = hit[m].mean()
    return out


def frame(job):
    from scipy.spatial import cKDTree
    fid, npy, n_top, cal, sets = job
    d, rng, xyz, o = C.way_grid(npy, n_top, cal); az = np.arctan2(d[..., 1], d[..., 0]); P = np.load(npy)[:, :3].astype(np.float64); tree = cKDTree(P[:, :2]); out = {}
    for key, (b, s) in sets.items():
        F = np.zeros((len(b), len(NAMES)))
        for i, x in enumerate(b.astype(np.float64)):
            view = np.degrees(np.abs(np.arctan2(x[1], x[0]) - x[6])) % 180; near = tree.query_ball_point(x[:2], np.hypot(x[3], x[4]) / 2 + 0.1)
            F[i, :7] = s[i], np.hypot(x[0], x[1]), x[3], x[4], x[5], min(view, 180 - view), C.inside(P[near], x).sum() if near else 0
            y = x.copy(); y[:3] -= o; F[i, 7:] = ray_features(az, d, rng, xyz, y)
        out[key] = F
    return fid, out


def rescore(X, y, half, cols):
    """Out-of-half probability that a box is true; half = 0 / 1 per box."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    j = [NAMES.index(c) for c in cols]; p = np.zeros(len(y))
    for h in (0, 1):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        p[half == h] = m.fit(X[half != h][:, j], y[half != h]).predict_proba(X[half == h][:, j])[:, 1]
    return p


def match(boxes, scores, gt, fids, thr):
    import waymo_target_residual as W
    return np.concatenate([W.greedy_match(gt[f], boxes[f].astype(np.float32), scores[f], thr)[0] >= 0 for f in fids])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=7); ap.add_argument('--stride', type=int, default=4); a = ap.parse_args()
    import _init_path  # noqa: F401
    import item182_waymo_gap_by_car as I
    from box_pattern_visual import TOP_CALIB
    z = np.load('/home/koyama/data/item182/gt.npz', allow_pickle=True); gt = z['gt'].item(); fids = list(gt)[::a.stride]; keep = set(fids); cal = pickle.load(open(TOP_CALIB, 'rb'))
    det = {}
    for (n, s) in DET:
        det[n, s] = {r['frame_id']: (r['boxes_lidar'][r['name'] == 'Car'], r['score'][r['name'] == 'Car']) for r in pickle.load(open(TOOLS.parent / 'output' / I.ROWS[n][s], 'rb')) if r['frame_id'] in keep}
    jobs = []
    for i in pickle.load(open(TOOLS.parent / 'data/waymo/waymo_infos_val.pkl', 'rb')):
        pc = i['point_cloud']; f = i.get('frame_id', pc['lidar_sequence'] + '_%03d' % pc['sample_idx'])
        if f in keep:
            jobs.append((f, str(TOOLS.parent / 'data/waymo/waymo_processed_data' / pc['lidar_sequence'] / ('%04d.npy' % pc['sample_idx'])), int(i['num_points_of_each_lidar'][0]), cal[pc['lidar_sequence']],
                         {k: (v[f][0], v[f][1]) for k, v in det.items()}))
    assert len(jobs) == len(fids); feat = {}
    with Pool(a.workers) as pool:
        for n, (f, o) in enumerate(pool.imap_unordered(frame, jobs, chunksize=4)):
            feat[f] = o
            if n % 500 == 0:
                print('%d frames' % n, flush=True)
    seg = {s: i % 2 for i, s in enumerate(sorted({f[:-4] for f in fids}))}; n_gt = sum(len(gt[f]) for f in fids); rep = {'frames': len(fids), 'cars': n_gt}
    print('%d frames, %d segments, %d cars' % (len(fids), len(seg), n_gt)); print('| detector | seed | IoU | raw | B0 | B1 | R | R - B1 | R - raw |\n|' + '---|' * 9)
    for (n, s), v in det.items():
        boxes = {f: v[f][0] for f in fids}; raw = np.concatenate([v[f][1] for f in fids]); X = np.concatenate([feat[f][n, s] for f in fids]); cnt = np.cumsum([0] + [len(boxes[f]) for f in fids])
        half = np.concatenate([np.full(len(boxes[f]), seg[f[:-4]]) for f in fids]); split = lambda p: {f: p[cnt[i]:cnt[i + 1]] for i, f in enumerate(fids)}  # noqa: E731
        y = {t: match(boxes, split(raw), gt, fids, t) for t in (0.7, 0.5)}; P = {'raw': raw, **{k: rescore(X, y[0.7], half, c) for k, c in SETS.items()}}
        for t in (0.7, 0.5):
            r = {k: I.ap_r40(p, match(boxes, split(p), gt, fids, t), n_gt) for k, p in P.items()}; rep['%s_%d_%.1f' % (n, s, t)] = r
            print('| %s | %d | %.1f | %.2f | %.2f | %.2f | %.2f | %+.2f | %+.2f |' % (n, s, t, r['raw'], r['B0'], r['B1'], r['R'], r['R'] - r['B1'], r['R'] - r['raw']), flush=True)
        if n == 'ACC':
            m = raw >= CUT; Q = {k: rescore(X[m], y[0.5][m], half[m], c) for k, c in SETS.items()}; t5 = y[0.5][m]
            f = {k: float((q[~t5] < np.quantile(q[t5], 0.05)).mean()) for k, q in Q.items()}; rep['filter_%d' % s] = dict(f, false=float((~t5).mean()), n=int(m.sum()))
            print('filter at score >= %.1f, seed %d: %d boxes, %.3f false; false boxes removed at 95 %% of the true ones kept: %s' % (CUT, s, m.sum(), (~t5).mean(), ', '.join('%s %.3f' % x for x in f.items())), flush=True)
            for i in range(7, len(NAMES)):
                print('   %-12s true %.3f false %.3f' % (NAMES[i], np.nanmean(X[m][t5, i]), np.nanmean(X[m][~t5, i])))
    Path(a.out).mkdir(parents=True, exist_ok=True); json.dump(rep, open(Path(a.out) / 'report.json', 'w')); pickle.dump(feat, open(Path(a.out) / 'features.pkl', 'wb'))


if __name__ == '__main__':
    main()
