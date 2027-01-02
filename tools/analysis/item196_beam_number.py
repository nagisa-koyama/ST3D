"""Item 196 (experiments_md episodes/20270102_02), ANALYSIS, W->N (development): half and twice as many random beams as item 194's row R, at R's number of points.
CPU, Waymo TRAIN clouds and source labels. Run from tools/.

    python analysis/item196_beam_number.py step <frames> <out.json>      the azimuth step of each arm: the expected points per frame within 70 m (every beam's points at that step times the
                                                                         probability with which the arm keeps the beam) within 0.5 % of R's. Next step = last step x count / R's count, to 0.001 deg
    python analysis/item196_beam_number.py cars <frames> <draws> <out.json>      the committed configs: beams per sample, points per frame and 5-m bin, beams and points on a car, cars without a point
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from pcdet.datasets.waymo import waymo_rings as W  # noqa: E402

R_CFG = 'cfgs/da-ieee-access-analysis/item194/centerpoint-item194-w2n-randomrows.yaml'
CFG = {'twice': 'cfgs/da-ieee-access-analysis/item196/centerpoint-item196-w2n-beams-twice.yaml', 'half': 'cfgs/da-ieee-access-analysis/item196/centerpoint-item196-w2n-beams-half.yaml'}
SPACING = {'twice': 0.665, 'half': 2.66}
NATIVE, TOL, TRIALS = 360.0 / W.W_TOP, 0.005, 8
DIST = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 75), (0, 75)]


def next_step(az, count, ref):
    return round(az * count / ref, 3)


def frames_of(n):
    from analysis.item194_random_rows_check import load_cfg
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    c = load_cfg(R_CFG); ds, _, _ = build_dataloader(dataset_cfg=c.DATA_CONFIG, class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0, logger=common_utils.create_logger(), training=True, model_ontology=c.get('ONTOLOGY'))
    return ds, pickle.load(open(c.DATA_CONFIG.RING_PATTERN.TOP_CALIB, 'rb')), list(range(0, len(ds.infos), max(1, len(ds.infos) // n)))[:n]


def top_of(ds, calib, i):
    info = ds.infos[i]; raw, cnt = ds._raw_frame(info), np.asarray(info['num_points_of_each_lidar']).astype(int); top = raw[:cnt[0]]; q = calib[info['point_cloud']['lidar_sequence']]
    beam, col, _, inc, _ = W.top_beam_ids(top[:, :3], q['extrinsic'], q['inclinations']); return info, top, beam, col, inc, top[:, 5] == -1


def per_beam(beam, col, inc, ok, az, phase):
    """Points of every beam that the azimuth step leaves (1.33 is not used: every beam is given as kept)."""
    keep, _ = W.ring_pattern_mask(beam, col, inc, 1.33, az, 0.0, phase, kept_beams=np.arange(len(inc))); return np.bincount(beam[keep & ok], minlength=len(inc))


def step(n, out):
    ds, calib, idx = frames_of(n); rng = np.random.default_rng(196); F = []
    for j, i in enumerate(idx):
        _, top, beam, col, inc, ok = top_of(ds, calib, i); F.append((beam, col, inc, ok & (np.hypot(top[:, 0], top[:, 1]) < 70), rng.random()))
        if j % 50 == 0:
            print('frame', j, flush=True)
    expected = lambda s, az: float(np.mean([W.row_keep_probability(inc, s) @ per_beam(beam, col, inc, ok, az, ph) for beam, col, inc, ok, ph in F]))
    ref = expected(1.33, 0.332); res = dict(frames=len(idx), r_points=ref, native_step=NATIVE, arms={})
    print('R (1.33 deg, 0.332 deg): %.0f expected points per frame within 70 m' % ref)
    for arm, s in SPACING.items():
        az, chosen, trials = round(0.332 * 1.33 / s, 3), None, []
        for _ in range(TRIALS):
            if az < NATIVE:
                trials.append(dict(az=az, stopped='below the native step')); break
            count = expected(s, az); trials.append(dict(az=az, points=count, ratio=count / ref)); print('%s (%.3f deg): step %.3f -> %.0f points, %.4f of R' % (arm, s, az, count, count / ref), flush=True)
            if abs(count / ref - 1) <= TOL:
                chosen = az; break
            az = next_step(az, count, ref)
        res['arms'][arm] = dict(spacing=s, az=chosen, trials=trials)
    json.dump(res, open(out, 'w'), indent=1); ok = all(a['az'] for a in res['arms'].values()); print('STEPS FOUND' if ok else 'NO STEP'); return 0 if ok else 1


def cars(n, draws, out):
    from analysis.item194_random_rows_check import load_cfg
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils as U
    arms = {'R': R_CFG, **CFG}; rp = {a: load_cfg(c).DATA_CONFIG.RING_PATTERN for a, c in arms.items()}; assert all(r.ROW_DRAW == 'random' for r in rp.values())
    ds, calib, idx = frames_of(n); rng = np.random.default_rng(1961); S = {a: dict(beams=[], points=[], bins=np.zeros(14), cars=[], empty=[]) for a in arms}
    for j, i in enumerate(idx):
        info, top, beam, col, inc, ok = top_of(ds, calib, i); d = np.hypot(top[:, 0], top[:, 1]); an = info['annos']; b = np.asarray(an['gt_boxes_lidar'])[np.asarray(an['name']) == 'Vehicle'][:, :7].astype(np.float32)
        inside = U.points_in_boxes_cpu(top[:, :3].astype(np.float32), b) > 0 if len(b) else None
        for _ in range(draws):
            for a, r in rp.items():
                kept = W.random_rows(inc, r.SPACING_DEG, rng.random(), rng); keep = W.ring_pattern_mask(beam, col, inc, r.SPACING_DEG, r.AZ_RES_DEG, 0.0, rng.random(), kept_beams=kept)[0] & ok; s = S[a]
                s['beams'].append(len(kept)); s['points'].append(int((keep & (d < 70)).sum())); s['bins'] += np.histogram(d[keep], bins=np.arange(0, 75, 5))[0]
                if inside is not None:
                    for k in np.flatnonzero((inside & ok).sum(1) > 0):
                        q = inside[k] & keep; s['cars'].append((float(np.hypot(*b[k, :2])), len(np.unique(beam[q])), int(q.sum())))
        if j % 50 == 0:
            print('frame', j, flush=True)
    res = dict(frames=len(idx), draws=draws); m = len(idx) * draws
    for a, s in S.items():
        c = np.asarray(s['cars'], float); res[a] = dict(beams=float(np.mean(s['beams'])), points=float(np.mean(s['points'])), bins=(s['bins'] / m).round(1).tolist(), cars={'%d-%d' % (lo, hi): dict(n=int(len(v)), beams=float(v[:, 1].mean()), points=float(v[:, 2].mean()), empty=float((v[:, 2] == 0).mean())) for lo, hi in DIST for v in [c[(c[:, 0] >= lo) & (c[:, 0] < hi)]]})
        res[a]['points_ratio'] = res[a]['points'] / res['R']['points']; res[a]['bins_ratio'] = (np.array(res[a]['bins']) / np.maximum(res['R']['bins'], 1e-9)).round(3).tolist()
        print('%-5s beams %.1f, points %.0f (%.3f of R), per 5-m bin over R %s' % (a, res[a]['beams'], res[a]['points'], res[a]['points_ratio'], res[a]['bins_ratio']))
    print('\ncars the full cloud sees: beams on the car, points, share without a point')
    for k in res['R']['cars']:
        print('%6s m | %s' % (k, ' | '.join('%s %5.2f %6.1f %.3f' % (a, *(res[a]['cars'][k][x] for x in ('beams', 'points', 'empty'))) for a in S)))
    json.dump(res, open(out, 'w'), indent=1); passed = all(abs(res[a]['points_ratio'] - 1) <= 0.03 for a in CFG); print('CARS DONE, points within 3 %' if passed else 'FAILED: points per frame'); return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(step(int(sys.argv[2]), sys.argv[3]) if sys.argv[1] == 'step' else cars(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
