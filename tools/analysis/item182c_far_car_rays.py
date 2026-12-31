"""Item 182c (experiments_md 20261003_05 §5): what happens to every laser firing aimed at a far car, on nuScenes and on Waymo.

ANALYSIS ONLY (nuScenes train boxes, Waymo val boxes). CPU. Each sensor on its OWN firing grid, one scan, first returns: nuScenes' raw
.bin keeps one slot per firing (32 x ~1085, a non-return is a point next to the sensor), Waymo's TOP grid is 64 x 2650.
A firing whose ray crosses a car box is
    hit     its return lies in the box              occluded  its return lies > 0.5 m in front of the box
    none    no return                               behind    its return lies > 0.5 m beyond the box      near   any other return
Shares are over the non-occluded firings of cars at 40-75 m, shorter than 6 m, with >= 1 hit and >= 90 % of their firings not occluded.
`counted` = the `none` firings that the paper's missing-return rate sees: a run of 1-4 empty firings between two returns of the line that
agree in range within max(0.5 m, 2 %) (reflection_raydrop_m1.py).

    python3 analysis/item182c_far_car_rays.py OUT_DIR [--workers 7] [--nus_stride 10] [--way_stride 50]
"""
import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
HIT, OCC, NONE, BEHIND, NEAR = range(5)
MARGIN = 0.5
EDGES = (40.0, 50.0, 60.0, 75.0)


def counted_holes(rng):
    """(rows, cols) range grid, nan = no return -> bool grid: empty slots in runs of 1-4 whose two bracketing returns agree in range.
    Columns wrap around."""
    n_r, n_c = rng.shape; out = np.zeros(rng.shape, bool)
    for i in range(n_r):
        k = np.flatnonzero(np.isfinite(rng[i]))
        if len(k) < 2:
            continue
        nx = np.r_[k[1:], k[0] + n_c]; m = nx - k - 1; a, b = rng[i, k], rng[i, nx % n_c]
        for j in np.flatnonzero((m >= 1) & (m <= 4) & (np.abs(a - b) <= np.maximum(0.5, 0.02 * (a + b) / 2))):
            out[i, (k[j] + 1 + np.arange(m[j])) % n_c] = True
    return out


def ray_box(d, box):
    """Unit rays (n, 3) from the origin against an (x y z l w h yaw) box: (crosses, entry range, exit range)."""
    c, s = np.cos(box[6]), np.sin(box[6]); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    o = -(np.asarray(box[:3], np.float64) @ R); u = d @ R; e = np.asarray(box[3:6], np.float64) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (-e - o) / u, (e - o) / u
    lo, hi = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
    return (hi >= lo) & (lo > 0), lo, hi


def inside(xyz, box, grow=0.05):
    c, s = np.cos(box[6]), np.sin(box[6]); q = xyz - np.asarray(box[:3], np.float64)
    q = np.c_[q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c, q[:, 2]]
    return np.all(np.abs(q) <= np.asarray(box[3:6], np.float64) / 2 + grow, 1)


def classify(rng, in_box, lo, hi):
    c = np.full(len(rng), NEAR); v = np.isfinite(rng)
    c[~v] = NONE; c[v & (rng > hi + MARGIN)] = BEHIND; c[v & (rng < lo - MARGIN)] = OCC; c[v & in_box] = HIT
    return c


def car_rays(d, rng, xyz, hole, box):
    """d (R, C, 3) unit rays, rng (R, C) nan = none, xyz (R, C, 3), hole (R, C); all about the sensor. One row per crossing firing:
    row, col, class, relative height of the entry point, horizontal position 0-1 across the car, counted hole."""
    az0 = np.arctan2(box[1], box[0]); half = np.hypot(box[3], box[4]) / 2 / max(np.hypot(box[0], box[1]), 1.0) * 1.2
    az = np.arctan2(d[..., 1], d[..., 0]); da = np.mod(az - az0 + np.pi, 2 * np.pi) - np.pi
    r, c = np.nonzero(np.abs(da) <= half)
    ok, lo, hi = ray_box(d[r, c], box); r, c, lo, hi = r[ok], c[ok], lo[ok], hi[ok]
    if not len(r):
        return np.zeros((0, 6))
    cls = classify(rng[r, c], inside(np.nan_to_num(xyz[r, c], nan=1e6), box), lo, hi)
    h = (d[r, c, 2] * lo - (box[2] - box[5] / 2)) / box[5]; a = da[r, c]
    return np.c_[r, c, cls, np.clip(h, 0, 1), (a - a.min()) / max(np.ptp(a), 1e-9), hole[r, c]]


def nus_grid(path):
    p = np.fromfile(path, np.float32).reshape(-1, 5); n = len(p) // 32
    assert len(p) == 32 * n and np.array_equal(p[:, 4].astype(int), np.arange(len(p)) % 32)
    xyz = p[:, :3].reshape(n, 32, 3).transpose(1, 0, 2).astype(np.float64); r = np.linalg.norm(xyz, axis=2)
    ok = r > 3.0; rng = np.where(ok, r, np.nan); d = np.zeros((32, n, 3)); k = np.arange(n)
    for i in range(32):
        v = np.flatnonzero(ok[i])
        if len(v) < 50:
            d[i] = (0, 0, 1); continue
        a = np.interp(k, v, np.unwrap(np.arctan2(xyz[i, v, 1], xyz[i, v, 0]))); e = np.median(np.arcsin(xyz[i, v, 2] / r[i, v]))
        d[i] = np.c_[np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.full(n, np.sin(e))]
    return d, rng, xyz


def way_grid(npy, n_top, cal):
    from box_pattern_visual import W_TOP, az_of_col, nearest_per_pixel, sensor_pose
    from pcdet.datasets.waymo.waymo_rings import top_beam_ids
    raw = np.load(npy)[:n_top, :3]; beam, col, _, inc, _ = top_beam_ids(raw, cal['extrinsic'], cal['inclinations'])
    pose = sensor_pose('waymo', extrinsic=cal['extrinsic']); q = raw.astype(np.float64) - pose['origin']; rr = np.linalg.norm(q, axis=1)
    up, ui, ur = nearest_per_pixel(beam * W_TOP + np.floor(col).astype(np.int64) % W_TOP, rr)
    rng = np.full(len(inc) * W_TOP, np.nan); rng[up] = ur; xyz = np.full((len(inc) * W_TOP, 3), np.nan); xyz[up] = q[ui]
    th = az_of_col(np.arange(W_TOP), 'waymo', np.radians(pose['yaw_deg']))
    d = np.stack([np.cos(inc)[:, None] * np.cos(th), np.cos(inc)[:, None] * np.sin(th), np.repeat(np.sin(inc)[:, None], W_TOP, 1)], 2)
    return d @ pose['rot'].T, rng.reshape(len(inc), -1), xyz.reshape(len(inc), W_TOP, 3), pose['origin']


def frame(job):
    kind, path, extra, boxes = job
    if kind == 'nus':
        d, rng, xyz = nus_grid(path); o = np.zeros(3)
    else:
        d, rng, xyz, o = way_grid(path, *extra)
    hole = counted_holes(rng); out = []
    for b in boxes:
        b = np.array(b, np.float64); dist = np.hypot(b[0], b[1]); b[:3] -= o; q = car_rays(d, rng, xyz, hole, b)
        view = np.degrees(np.abs(np.arctan2(b[1], b[0]) - b[6])) % 180
        if len(q) and (q[:, 2] == HIT).any():
            out.append((dist, min(view, 180 - view), b[3], q.astype(np.float32)))
    return kind, extra if kind == 'nus' else None, out


def report(cars, name):
    print('\n## %s' % name)
    print('| range | cars | firings per car | hit | none | behind | near | none that is counted | rows of the car with a hit | firings in rows with a hit: hit | '
          'none inside / outside the hit span | behind inside / outside | hit by fifth across the car | hit by height quarter |\n|' + '---|' * 14)
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        sel = [c for c in cars if a <= c[0] < b and c[2] < 6 and (c[3][:, 2] != OCC).mean() >= 0.9]
        if not sel:
            continue
        q = np.concatenate([np.c_[c[3], np.full(len(c[3]), i)] for i, c in enumerate(sel)]); q = q[q[:, 2] != OCC]; k = q[:, 2]
        key = q[:, 6] * 100 + q[:, 0]; uk, inv = np.unique(key, return_inverse=True); hit = k == HIT
        lo = np.full(len(uk), np.inf); hi = np.full(len(uk), -np.inf); np.minimum.at(lo, inv[hit], q[hit, 4]); np.maximum.at(hi, inv[hit], q[hit, 4])
        has = np.isfinite(lo)[inv]; ins = has & (q[:, 4] >= lo[inv]) & (q[:, 4] <= hi[inv]); h = q[has]; n = max(has.sum(), 1)
        part = lambda c: '%.3f / %.3f' % (((k == c) & ins).sum() / n, ((k == c) & has & ~ins).sum() / n)  # noqa: E731
        print('| %d-%d m | %d | %.1f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %s | %s | %s | %s |' % (
            a, b, len(sel), len(q) / len(sel), hit.mean(), (k == NONE).mean(), (k == BEHIND).mean(), (k == NEAR).mean(),
            q[k == NONE, 5].mean(), np.isfinite(lo).mean(), (h[:, 2] == HIT).mean(), part(NONE), part(BEHIND),
            ' '.join('%.2f' % hit[np.minimum((q[:, 4] * 5).astype(int), 4) == i].mean() for i in range(5)),
            ' '.join('%.2f' % hit[np.minimum((q[:, 3] * 4).astype(int), 3) == i].mean() for i in range(4))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--nus_stride', type=int, default=10); ap.add_argument('--way_stride', type=int, default=50); a = ap.parse_args()
    import _init_path  # noqa: F401
    root = TOOLS.parent / 'data'; jobs = []; far = lambda b: (np.hypot(b[:, 0], b[:, 1]) >= 40) & (np.hypot(b[:, 0], b[:, 1]) < 75)  # noqa: E731
    for i in pickle.load(open(root / 'nuscenes/v1.0-trainval/nuscenes_infos_10sweeps_train.pkl', 'rb'))[::a.nus_stride]:
        if not len(i['gt_names']):
            continue
        b = np.asarray(i['gt_boxes'], np.float64).reshape(len(i['gt_names']), -1)[:, :7]; m = (np.asarray(i['gt_names']) == 'car') & far(b)
        if m.any():
            jobs.append(('nus', str(root / 'nuscenes/v1.0-trainval' / i['lidar_path']), None, b[m]))
    from box_pattern_visual import TOP_CALIB
    cal = pickle.load(open(TOP_CALIB, 'rb'))
    for i in pickle.load(open(root / 'waymo/waymo_infos_val.pkl', 'rb'))[::a.way_stride]:
        nm = np.asarray(i['annos']['name'])
        if not len(nm):
            continue
        b = np.asarray(i['annos']['gt_boxes_lidar'], np.float64).reshape(len(nm), -1)[:, :7]; m = (nm == 'Vehicle') & far(b); pc = i['point_cloud']
        if m.any():
            jobs.append(('way', str(root / 'waymo/waymo_processed_data' / pc['lidar_sequence'] / ('%04d.npy' % pc['sample_idx'])),
                         (int(i['num_points_of_each_lidar'][0]), cal[pc['lidar_sequence']]), b[m]))
    cars = {'nus': [], 'way': []}
    with Pool(a.workers) as pool:
        for kind, _, o in pool.imap_unordered(frame, jobs, chunksize=4):
            cars[kind] += o
    Path(a.out).mkdir(parents=True, exist_ok=True); pickle.dump(cars, open(Path(a.out) / 'far_car_rays.pkl', 'wb'))
    for kind, name in (('nus', 'nuScenes, one scan, HDL-32E grid'), ('way', 'Waymo, one scan, TOP grid')):
        report(cars[kind], name + ', all views')
        report([c for c in cars[kind] if c[1] < 30], name + ', seen from the front or rear')
        report([c for c in cars[kind] if c[1] >= 60], name + ', seen from the side')


if __name__ == '__main__':
    main()
