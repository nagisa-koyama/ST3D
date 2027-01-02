"""Checks of item 195's row before it trains (experiments_md episodes/20270102_01 §6): the accumulated nuScenes points on surfaces that the present frame scans.
CPU, source clouds and source labels only. Run from tools/.

    python analysis/item195_scanned_checks.py <old nuscenes_dataset.py> <NUSCENES_N008|NUSCENES_N015> <frames> <out.json>

Per frame, over strided TRAIN frames:
  identity   without the key the loader's cloud equals, byte for byte, the one of the old module given (`git show 2d69d15:pcdet/datasets/nuscenes/nuscenes_dataset.py`);
  rule       with the key it is that cloud minus the points which item 190b's / 193's own functions leave out (the rule as it was set on Waymo); the present frame stays whole;
  dose       share of the other frames' points left out, background and cars, per range; objects that hold points only in the other frames;
  why        for cars with 5 or more present points, what the present beams around a left-out point hit;
  time       seconds per cloud without and with the key.
"""
import importlib.util
import json
import sys
import time

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
import analysis.item193_accumulated_top as I  # noqa: E402
from analysis.item143_eq_checks import build, load_cfg, strided  # noqa: E402
from pcdet.datasets.nuscenes import scanned_surfaces as S  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

EQ = 'cfgs/da-ieee-access-analysis/item143/centerpoint-item143-eq-nuscenes2waymo.yaml'
X = 'cfgs/da-ieee-access-analysis/item195/centerpoint-item195-scanned-nuscenes2waymo.yaml'
BANDS = ((0, 20), (20, 35), (35, 50), (50, 80))
WHY = ('beams hit the object there', 'hidden by something else', 'hidden by the object itself', 'beams pass behind it', 'no return', 'outside the lines', 'something else within 0.5 m')
NEAR = 0.5


def reference_rule(acc, one, ring, boxes):
    """Items 190b and 193's functions on a nuScenes frame: what `scanned` must give."""
    g, mine = [I.claim(p[:, :3], list(boxes), 0.1, last=True) for p in (acc, one)]
    az, el, r, col = S.angles(acc); az1 = S.angles(one)[0]; out = np.zeros(len(acc), bool); bg = g < 0
    out[bg] = I._between(el[bg], r[bg], col[bg], *S.range_image(one, ring), I.M.TOL, I.M.MIN_GAP)
    for n, b in enumerate(boxes):
        i, q = np.flatnonzero(g == n), np.flatnonzero(mine == n)
        if len(i) and len(q):
            l, l1 = I.F.A.in_box(acc[i], b, 0.1)[1], I.F.A.in_box(one[q], b, 0.1)[1]
            out[i] = I.F.common(I.F.faces(l, b), az[i], l[:, 2], r[i], np.radians(41.33 / 31) * r[i], I.F.faces(l1, b), az1[q], l1[:, 2])
    return out, g, mine


def why(p, n, one, ring, mine):
    """What the 2 x 3 present beams around each point hit, as one of WHY."""
    _, _, r1, c1 = S.angles(one); row = S.N_RINGS - 1 - ring.astype(int); R, O = np.full((S.N_RINGS, S.N_COLS), np.nan), np.full((S.N_RINGS, S.N_COLS), -1); o = np.argsort(-r1, kind='stable'); R[row[o], c1[o]], O[row[o], c1[o]] = r1[o], mine[o]
    _, el, r, c = S.angles(p); line = np.radians(10.67) - np.arange(S.N_RINGS) * S.LINE_GAP; up = np.searchsorted(-line, -el, side='right') - 1; outside = (up < 0) | (up >= S.N_RINGS - 1); up = np.clip(up, 0, S.N_RINGS - 2)
    rr, cc = np.stack([up, up + 1] * 3, 1), np.stack([c - 1, c - 1, c, c, c + 1, c + 1], 1) % S.N_COLS; x, w = R[rr, cc], O[rr, cc]; d = x - r[:, None]
    with np.errstate(invalid='ignore'):
        there, other, own, behind = [m.any(1) for m in ((np.abs(d) <= NEAR) & (w == n), (d < -NEAR) & (w != n), (d < -NEAR) & (w == n), d > NEAR)]
    return np.select([outside, there, other, own, behind, np.isnan(x).all(1)], [5, 0, 1, 2, 3, 4], 6)


def main(old_path, block, n, out):
    log = common_utils.create_logger(); spec = importlib.util.spec_from_file_location('pcdet.datasets.nuscenes.old_nuscenes_dataset', old_path); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    eq, x = build(load_cfg(EQ), block, log), build(load_cfg(X), block, log); m = eq.dataset_cfg.MAX_SWEEPS
    assert not eq.dataset_cfg.get('KEEP_SCANNED_SURFACES', False) and x.dataset_cfg.KEEP_SCANNED_SURFACES and len(eq.infos) == len(x.infos) and m == x.dataset_cfg.MAX_SWEEPS == dict(NUSCENES_N008=22, NUSCENES_N015=17)[block]
    same = rule = 0; t = [[], []]; bands = np.zeros((3, 2, len(BANDS))); share_present = [[], []]; cars, only_past, held, reasons = [], [0, 0], [0, 0], {k: [] for k in ('left out', 'kept')}
    frames = strided(len(eq.infos), n)
    for c, i in enumerate(frames):
        info = eq.infos[i]; before = old.NuScenesDataset.get_lidar_with_sweeps(eq, i, m); t0 = time.time(); a = eq.get_lidar_with_sweeps(i, m); t1 = time.time(); b = x.get_lidar_with_sweeps(i, m); t2 = time.time(); t[0].append(t1 - t0); t[1].append(t2 - t1)
        same += np.array_equal(before, a) and before.dtype == a.dtype
        raw = np.fromfile(str(eq.root_path / info['lidar_path']), np.float32).reshape(-1, 5); raw = eq.remove_ego_points(raw, center_radius=1.5); k = len(raw); assert np.array_equal(a[:k, :4], raw[:, :4])
        boxes = np.asarray(info['gt_boxes'])[:, :7].astype(np.float64); ok, g, mine = reference_rule(a[k:], raw, raw[:, 4], boxes); rule += np.array_equal(b, a[np.concatenate([np.ones(k, bool), ok])])
        r = np.hypot(a[k:, 0], a[k:, 1]); car = np.isin(g, np.flatnonzero(np.asarray(info['gt_names']) == 'car'))
        for j, s in enumerate((g < 0, car, (g >= 0) & ~car)):
            for h, (lo, hi) in enumerate(BANDS):
                q = s & (r >= lo) & (r < hi); bands[j, 0, h] += q.sum(); bands[j, 1, h] += (q & ~ok).sum()
        near = np.hypot(raw[:, 0], raw[:, 1]) < 70; share_present[0].append(near.sum() / (near.sum() + (r < 70).sum())); share_present[1].append(near.sum() / (near.sum() + (ok & (r < 70)).sum()))
        for j, name in enumerate(info['gt_names']):
            q, n1 = g == j, int((mine == j).sum())
            if q.any() or n1:
                held[int(name == 'car')] += 1; only_past[int(name == 'car')] += n1 == 0
            if name == 'car' and n1 >= 5 and q.any():
                d = float(np.hypot(*boxes[j, :2])); cars.append([d, n1, int(q.sum()), int((q & ~ok).sum())]); w = why(a[k:][q], j, raw, raw[:, 4], mine)
                for s, v in (('left out', ~ok[q]), ('kept', ok[q])):
                    reasons[s].append((np.bincount(w[v], minlength=7) / q.sum()).tolist())
        if c % 10 == 0:
            log.info('%s %d / %d: identity %d, rule %d, %.2f s / %.2f s' % (block, c + 1, len(frames), same, rule, np.median(t[0]), np.median(t[1])))
    cars = np.array(cars, float); frac = cars[:, 3] / cars[:, 2]; sel = [(cars[:, 0] >= lo) & (cars[:, 0] < hi) for lo, hi in BANDS]
    res = dict(check='item195', block=block, frames=len(frames), identity=int(same), rule=int(rule), passed=bool(same == rule == len(frames)), seconds=[float(np.median(v)) for v in t], bands=BANDS,
               left_out={k: dict(points=bands[j, 0].tolist(), share=(bands[j, 1] / np.maximum(bands[j, 0], 1)).round(4).tolist(), pooled=float(bands[j, 1].sum() / max(bands[j, 0].sum(), 1))) for j, k in enumerate(('background', 'car', 'other object'))},
               present_share=dict(eq=float(np.mean(share_present[0])), x=float(np.mean(share_present[1]))), objects=dict(car=dict(held=held[1], only_past=only_past[1]), other=dict(held=held[0], only_past=only_past[0])),
               cars=dict(n=len(cars), mean_left_out=float(frac.mean()), per_band=[[int(s.sum()), float(frac[s].mean()) if s.any() else None] for s in sel]),
               why=dict(names=WHY, **{k: [np.mean(v, 0).round(4).tolist()] + [np.asarray(v)[s].mean(0).round(4).tolist() if s.any() else None for s in sel] for k, v in reasons.items()}))
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1)); return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]))
