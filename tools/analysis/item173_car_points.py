"""Item 173 (experiments_md 20261003_05 §5 item 173): where do a car's points lie in height against its box, in one nuScenes frame, in
the accumulated cloud, and on KITTI? The user, 2026-12-31: the pitch changes between the accumulated frames may spread the points
vertically. ANALYSIS of TRAIN labels, nothing is trained and nothing here sets a value of the method. CPU.

From ST3D/tools inside the container:   python3 analysis/item173_car_points.py OUT [--frames 600] [--procs 7]

Per labelled car, raw sensor frame, metres:
  top     box top - 98 % height of the points over the upper half of the box (footprint, up to 0.6 m above the top; >= 10 points)
  bottom  box bottom - median height of the ground returns around the footprint (0.3 to 1.2 m outside, within 0.5 m; >= 5 points)
  over    share of the points between the box centre and 0.6 m above the top that lie more than 2 cm above the top
  d       nuScenes alone: median over the stacked frames of the height of the car's upper surface in an earlier frame minus the anchor's, in
          the 0.25-m cells of the box's interior that both frames hit (>= 3 cells); `absd` the median of its absolute value
A detector that learns where the box stands over the points of nuScenes and applies it on KITTI errs by
  e_top = top(nuScenes) - top(KITTI),  e_bottom = bottom(nuScenes) - bottom(KITTI),  centre (e_top + e_bottom) / 2,  size e_top - e_bottom.
With --dts the second nuScenes cloud is DTS's instead of the accumulated one: the same single frame with its lines interpolated
(TRAIN_BEAM_UPSAMPLE of row 1a's config); KITTI is read from the first run's OUT/kitti.npy.
The reading is in the report. Test: tests/test_item173_car_points.py.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (TOOLS, TOOLS / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EDGES = [0, 10, 20, 30, 40, 60]
ABOVE, CELL = 0.6, 0.25
KITTI = TOOLS.parent / 'data/kitti'
_D = {}


def to_box(p, b):
    c, s = np.cos(b[6]), np.sin(b[6])
    q = p[:, :3] - b[:3]
    return np.stack([q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c, q[:, 2]], 1)


def gaps(q, l, w, h):
    """(top, bottom, over, number of upper points) of one car from the points in its box frame, NaN where there are too few."""
    ax, ay = np.abs(q[:, 0]) - l / 2, np.abs(q[:, 1]) - w / 2
    z = q[(ax <= 0) & (ay <= 0) & (q[:, 2] > 0) & (q[:, 2] <= h / 2 + ABOVE), 2]
    out = np.maximum(ax, ay)
    g = q[(out >= 0.3) & (out <= 1.2) & (np.abs(q[:, 2] + h / 2) <= 0.5), 2]
    return (h / 2 - np.percentile(z, 98) if len(z) >= 10 else np.nan, -h / 2 - np.median(g) if len(g) >= 5 else np.nan,
            np.mean(z > h / 2 + 0.02) if len(z) >= 10 else np.nan, len(z))


def surface(q, l, w, h):
    """{cell: height of the upper surface} over the interior of the box."""
    m = (np.abs(q[:, 0]) <= l / 2 - 0.3) & (np.abs(q[:, 1]) <= w / 2 - 0.3) & (q[:, 2] > 0) & (q[:, 2] <= h / 2 + ABOVE)
    out = {}
    for x, y, z in q[m]:
        k = (int(np.floor(x / CELL)), int(np.floor(y / CELL)))
        out[k] = max(z, out.get(k, -9.))
    return out


def displacement(q, t, l, w, h):
    """Signed and absolute median over the earlier frames of the upper surface's height against the anchor frame's."""
    a, d = surface(q[t == 0], l, w, h), []
    if len(a) >= 3:
        for k in np.unique(t[t != 0]):
            e = surface(q[t == k], l, w, h)
            both = a.keys() & e.keys()
            if len(both) >= 3:
                d.append(np.median([e[c] - a[c] for c in both]))
    return (np.median(d), np.median(np.abs(d))) if d else (np.nan, np.nan)


def dts_frame(i):
    """One frame as recorded and with DTS's interpolated lines, one draw per frame."""
    up, raw = _D['dts'], _D['raw']
    assert up.infos[i]['lidar_path'] == raw.infos[i]['lidar_path']
    np.random.seed(i)
    p1, p2 = (np.asarray(d.get_lidar_with_sweeps(i, max_sweeps=1), np.float64) for d in (raw, up))
    info, rows = up.infos[i], []
    for name, b in zip(info['gt_names'], np.asarray(info['gt_boxes'], float)[:, :7]):
        r = np.hypot(b[0], b[1])
        if name == 'car' and r < EDGES[-1]:
            rows.append((r, *(x for p in (p1, p2) for x in gaps(to_box(near(p, b), b), *b[3:6])), np.nan, np.nan))
    return rows, len(p1), len(p2)


def near(p, b):
    return p[np.hypot(p[:, 0] - b[0], p[:, 1] - b[1]) <= np.hypot(b[3], b[4]) / 2 + 1.3]


def nus_frame(task):
    block, i = task
    ds = _D[block]
    info = ds.infos[i]
    p = np.asarray(ds.get_lidar_with_sweeps(i, max_sweeps=ds.dataset_cfg.MAX_SWEEPS), np.float64)
    rows = []
    for name, b in zip(info['gt_names'], np.asarray(info['gt_boxes'], float)[:, :7]):
        r = np.hypot(b[0], b[1])
        if name != 'car' or r >= EDGES[-1]:
            continue
        n = near(p, b); q = to_box(n, b); t = np.round(n[:, -1], 4)
        one, st = gaps(q[t == 0], *b[3:6]), gaps(q, *b[3:6])
        rows.append((r, *one, *st, *displacement(q, t, *b[3:6])))
    return rows


def kitti_frame(info):
    a = info['annos']
    p = np.fromfile(KITTI / 'training/velodyne' / (info['point_cloud']['lidar_idx'] + '.bin'), np.float32).reshape(-1, 4).astype(np.float64)
    rows = []
    for k, b in enumerate(np.asarray(a['gt_boxes_lidar'], float)):
        r = np.hypot(b[0], b[1])
        moderate = a['occluded'][k] <= 1 and a['truncated'][k] <= 0.3 and a['bbox'][k][3] - a['bbox'][k][1] > 25
        if a['name'][k] == 'Car' and moderate and r < EDGES[-1]:
            rows.append((r, *gaps(to_box(near(p, b), b), *b[3:6])))
    return rows


def med(v):
    v = v[~np.isnan(v)]
    return (np.median(v), len(v)) if len(v) >= 30 else (np.nan, len(v))


def report(N, K):
    """One line per range bin; cm. `one` = the anchor frame alone, `stack` = the accumulated cloud."""
    out = {}
    print('median, cm: box top over the highest points, box bottom over the ground | expected error on KITTI: size, centre (top, bottom)')
    for lo, hi in list(zip(EDGES, EDGES[1:])) + [(0, EDGES[-1])]:
        n, k = N[(N[:, 0] >= lo) & (N[:, 0] < hi)], K[(K[:, 0] >= lo) & (K[:, 0] < hi)]
        kt, kb = 100 * med(k[:, 1])[0], 100 * med(k[:, 2])[0]
        print('%2d-%2d m  KITTI %+5.1f %+5.1f, over %.3f (n %d / %d)' % (lo, hi, kt, kb, med(k[:, 3])[0], med(k[:, 1])[1], med(k[:, 2])[1]))
        for name, c in (('one', 1), ('stack', 5)):
            t, b = 100 * med(n[:, c])[0], 100 * med(n[:, c + 1])[0]
            et, eb = t - kt, b - kb
            out['%s_%d' % (name, lo) if hi - lo < 60 else name] = dict(size=et - eb, centre=(et + eb) / 2, top=et, bottom=eb)
            print('   nuScenes %-5s %+5.1f %+5.1f, over %.3f (n %d / %d) | %+5.1f %+5.1f (%+5.1f %+5.1f)' % (
                name, t, b, med(n[:, c + 2])[0], med(n[:, c])[1], med(n[:, c + 1])[1], et - eb, (et + eb) / 2, et, eb))
        d, a = n[:, 9], n[:, 10]
        v = d[~np.isnan(d)]
        print('   earlier frames against the anchor on the same car: d %+.1f, 10 / 90 %% %s, |d| %.1f (n %d)' % (
            100 * med(d)[0], ' / '.join('%+.1f' % (100 * x) for x in np.percentile(v, [10, 90])) if len(v) >= 30 else '-', 100 * med(a)[0], len(v)))
    return out


def main_dts(a, fx, log):
    import copy
    import multiprocessing as mp
    c = fx.load_cfg('cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe-dts-start-int255-nuscenes2kitti.yaml')
    one = copy.deepcopy(c.DATA_CONFIG)
    assert one.pop('TRAIN_BEAM_UPSAMPLE', None) is not None and c.DATA_CONFIG.get('TRAIN_BEAM_UPSAMPLE') is not None
    print('DTS interpolation:', c.DATA_CONFIG.TRAIN_BEAM_UPSAMPLE)
    _D['dts'], _D['raw'] = fx.build(c, c.DATA_CONFIG, True, log), fx.build(c, one, True, log)
    idx = [int(i) for i in np.linspace(0, len(_D['dts'].infos) - 1, 2 * a.frames)]
    with mp.get_context('fork').Pool(a.procs) as pool:
        got = pool.map(dts_frame, idx, chunksize=4)
    N, K = np.array([r for g in got for r in g[0]]), np.load(Path(a.out) / 'kitti.npy')
    print('points per frame %.0f -> %.0f; %d cars. `stack` below = DTS\'s interpolated frame' % (*np.mean([g[1:] for g in got], 0), len(N)))
    np.save(Path(a.out) / 'dts.npy', N)
    json.dump(report(N, K), open(Path(a.out) / 'expected_dts.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--frames', type=int, default=600); ap.add_argument('--procs', type=int, default=7)
    ap.add_argument('--dts', action='store_true')
    a = ap.parse_args()
    import multiprocessing as mp
    import _init_path  # noqa: F401
    from pcdet.utils import common_utils
    import fig_example_clouds_dump_a4 as a4
    import fig_example_preceding_car_dump as pc
    c, log = pc.fx.load_cfg(a4.A4_TEACHER), common_utils.create_logger()
    if a.dts:
        return main_dts(a, pc.fx, log)
    tasks = []
    for block, depth in (('NUSCENES_N008', 22), ('NUSCENES_N015', 17)):
        assert int(c.DATA_CONFIGS[block].MAX_SWEEPS) == depth
        _D[block] = pc.fx.build(c, c.DATA_CONFIGS[block], True, log)
        tasks += [(block, int(i)) for i in np.linspace(0, len(_D[block].infos) - 1, a.frames)]
    ki = pickle.load(open(KITTI / 'kitti_infos_train.pkl', 'rb'))
    ki = [ki[int(i)] for i in np.linspace(0, len(ki) - 1, min(2 * a.frames, len(ki)))]
    with mp.get_context('fork').Pool(a.procs) as pool:
        nus = pool.map(nus_frame, tasks, chunksize=4)
        kit = pool.map(kitti_frame, ki, chunksize=8)
    K = np.array([r for f in kit for r in f])
    out, res = Path(a.out), {}
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'kitti.npy', K)
    for block in ('NUSCENES_N008', 'NUSCENES_N015', 'both'):
        N = np.array([r for f, t in zip(nus, tasks) if block in ('both', t[0]) for r in f])
        np.save(out / ('%s.npy' % block), N)
        print('\n=== %s: %d cars; KITTI %d cars' % (block, len(N), len(K)))
        res[block] = report(N, K)
    json.dump(res, open(out / 'expected.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
