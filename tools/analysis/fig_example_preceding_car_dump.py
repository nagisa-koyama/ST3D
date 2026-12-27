"""One training frame per sensor with an unoccluded preceding car, for a figure of the scan-pattern swap (paper session's
request, 2026-12-27). ANALYSIS only: labels are read to pick frames for a figure, never for a method; nothing is trained.

From ST3D/tools inside the container (CPU):
    python analysis/fig_example_preceding_car_dump.py --out /home/koyama/data/fig_examples/scan_pattern_20261227/preceding_car

The picked car B is the first one, in steps of STRIDE through the sensor's TRAIN frame list, that meets all of
  1. a Car box CAR_LENGTH m long;
  2. a preceding car: its centre is ahead of the sensor along the loader's forward axis by BANDS[0] m (BANDS[1] only if no
     frame passes in BANDS[0]), at most LATERAL m to the side, heading within HEADING deg of forward;
  3. unoccluded on the recorded cloud: (i) no other labelled box of any class whose nearest corner is nearer than B's overlaps
     B's azimuth span widened by MARGIN deg; (ii) of the points whose direction from the sensor falls inside the hull of B's
     8 corners in azimuth and elevation, less than SHARE lie more than NEARER m nearer than B's nearest corner;
  4. at least MIN_POINTS recorded points inside B.
PandaSet: one frame for both sensors; 1-4 on Pandar64, 3 and 4 on PandarGT's cloud of the same frame too.
The exports are fig_example_scan_pattern_dump's (same loaders, arrays and checks).
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_example_scan_pattern_dump as sp  # noqa: E402

fx = sp.fx
BANDS = ((12.0, 20.0), (10.0, 30.0))
LATERAL, HEADING, MARGIN, NEARER, SHARE = 1.0, 10.0, 1.0, 0.5, 0.01
CAR_LENGTH = (3.5, 5.5)
# sensor -> (Car names in the dataset's labels, stride, least points inside B)
SEARCH = {'kitti': ({'Car'}, 5, 200), 'waymo': ({'Vehicle'}, 25, 200), 'pandar64': ({'Car'}, 5, 200),
          'lyft64': ({'car'}, 5, 200), 'lyft40': ({'car'}, 5, 200), 'nuscenes': ({'car'}, 5, 40)}
ORDER = ['kitti', 'nuscenes', 'pandaset', 'lyft64', 'lyft40', 'waymo']
VIEWS = ['kitti', 'waymo', 'pandar64', 'pandargt', 'lyft64', 'lyft40', 'nuscenes']


def wrap(deg):
    return (np.asarray(deg, dtype=np.float64) + 180.0) % 360.0 - 180.0


def corners(box):
    x, y, z, dx, dy, dz, h = [float(v) for v in box[:7]]
    u = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]) * [dx, dy, dz]
    c, s = np.cos(h), np.sin(h)
    return np.stack([x + u[:, 0] * c - u[:, 1] * s, y + u[:, 0] * s + u[:, 1] * c, z + u[:, 2]], axis=1)


def placement(boxes, origin, forward_deg):
    """(ahead, left, heading difference in deg) of each box centre about the sensor, along the forward axis."""
    b = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1)
    f = np.radians(forward_deg)
    d = b[:, :2] - np.asarray(origin, dtype=np.float64)[:2]
    return (d[:, 0] * np.cos(f) + d[:, 1] * np.sin(f), -d[:, 0] * np.sin(f) + d[:, 1] * np.cos(f),
            wrap(np.degrees(b[:, 6]) - forward_deg))


def azimuth_span(box, origin):
    """(lowest, highest) azimuth of the box about the sensor in deg, unwrapped about its centre's azimuth."""
    c = np.asarray(box[:2], dtype=np.float64) - np.asarray(origin, dtype=np.float64)[:2]
    mid = np.degrees(np.arctan2(c[1], c[0]))
    v = corners(box)[:, :2] - np.asarray(origin, dtype=np.float64)[:2]
    rel = wrap(np.degrees(np.arctan2(v[:, 1], v[:, 0])) - mid)
    return mid + rel.min(), mid + rel.max()


def nearest_corner(box, origin):
    return float(np.linalg.norm(corners(box) - np.asarray(origin, dtype=np.float64)[:3], axis=1).min())


def boxes_in_front(boxes, k, origin, margin=MARGIN):
    """Rows of the other boxes that are nearer than box k (nearest corner) and overlap its azimuth span +- margin deg."""
    lo, hi = azimuth_span(boxes[k], origin)
    near, mid, out = nearest_corner(boxes[k], origin), (lo + hi) / 2, []
    for i in range(len(boxes)):
        if i == k or nearest_corner(boxes[i], origin) >= near:
            continue
        a, b = azimuth_span(boxes[i], origin)
        turn = wrap((a + b) / 2 - mid) - ((a + b) / 2 - mid)         # the same turn of the circle as box k
        if a + turn <= hi + margin and b + turn >= lo - margin:
            out.append(i)
    return out


def nearer_share(xyz, box, origin, nearer=NEARER):
    """(share of the points in the box's angular footprint that lie more than `nearer` m nearer than its nearest corner,
    number of points in the footprint). The footprint is the convex hull of the 8 corners in (azimuth, elevation)."""
    from scipy.spatial import ConvexHull
    o = np.asarray(origin, dtype=np.float64)[:3]
    c = np.asarray(box[:2], dtype=np.float64) - o[:2]
    mid = np.degrees(np.arctan2(c[1], c[0]))

    def angles(p):
        v = np.asarray(p, dtype=np.float64)[:, :3] - o
        return np.stack([wrap(np.degrees(np.arctan2(v[:, 1], v[:, 0])) - mid),
                         np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))], axis=1), np.linalg.norm(v, axis=1)
    hull = ConvexHull(angles(corners(box))[0])
    a, r = angles(xyz)
    inside = np.all(a @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1)
    n = int(inside.sum())
    return (float((r[inside] < nearest_corner(box, origin) - nearer).mean()) if n else 0.0), n


def visible(xyz, boxes, k, origin, min_points):
    """Conditions 3 and 4 for box k: (name of the first that fails or None, measured values)."""
    front = boxes_in_front(boxes, k, origin)
    v = dict(labelled_boxes_in_front=len(front))
    if front:
        return 'another labelled box in front', v
    pts = xyz() if callable(xyz) else xyz
    v['points_inside'] = sp.points_in_box(pts, boxes[k])
    share, n = nearer_share(pts, boxes[k], origin)
    v.update(points_in_footprint=n, share_nearer=round(share, 5))
    if v['points_inside'] < min_points:
        return 'fewer than %d points inside' % min_points, v
    return ('nearer points in the footprint' if share >= SHARE else None), v


def pick_preceding(sensor, ctx, n_frames, boxes_of, cloud_of, names=None, also=None, keep=None):
    """(frame index, record) of the first frame that passes; raises with the count of each failed condition otherwise.
    `keep(name)` restricts the frame list by name, `also(index, box)` adds a second sensor's (failure, values)."""
    car_names, stride, min_points = SEARCH[sensor]
    fwd = fx.forward_yaw_deg(sensor)
    fail, looked, cands = {}, 0, []

    def failed(why, n=1):
        fail[why] = fail.get(why, 0) + n
    lo, hi = BANDS[-1]
    for i in range(0, n_frames, stride):
        if keep is not None and not keep(names[i]):
            continue
        looked += 1
        boxes, labels, origin = boxes_of(i)
        if not len(boxes):
            continue
        b = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1)[:, :7]
        ahead, left, dh = placement(b, origin, fwd)
        car = np.isin(np.asarray(labels)[:len(b)], list(car_names)) & (b[:, 3] >= CAR_LENGTH[0]) & (b[:, 3] <= CAR_LENGTH[1])
        band = car & (ahead >= lo) & (ahead <= hi)
        side = band & (np.abs(left) <= LATERAL)
        ok = side & (np.abs(dh) <= HEADING)
        failed('car %g-%g m ahead but more than %g m to the side' % (lo, hi, LATERAL), int((band & ~side).sum()))
        failed('heading more than %g deg from forward' % HEADING, int((side & ~ok).sum()))
        cands += [(i, int(k), float(ahead[k])) for k in np.nonzero(ok)[0]]
    n_geom, tried = len(cands), set()
    print('[pick] %s: %d frames looked at (every %dth of %d), %d cars pass conditions 1 and 2' % (
        sensor, looked, stride, n_frames, n_geom), flush=True)
    for blo, bhi in BANDS:
        for i, k, a in cands:
            if (i, k) in tried or not blo <= a <= bhi:
                continue
            tried.add((i, k))
            boxes, _, origin = boxes_of(i)
            b = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1)[:, :7]
            why, v = visible(lambda: cloud_of(i), b, k, origin, min_points)
            second = None
            if why is None and also is not None:
                why, second = also(i, b[k])
            if why is not None:
                failed(why)
                continue
            _, left, dh = placement(b[k:k + 1], origin, fwd)
            rec = dict(box=[round(float(x), 4) for x in b[k]], ahead_m=round(a, 2), left_m=round(float(left[0]), 2),
                       heading_diff_deg=round(float(dh[0]), 1), band_m=[blo, bhi], **v)
            ctx['search'][sensor] = dict(frames_looked_at=looked, stride=stride, cars_passing_1_and_2=n_geom,
                                         cars_checked_for_occlusion=len(tried), failed=fail)
            if second is not None:
                ctx['picked']['pandargt'] = dict(second)
            print('[pick] %s: frame index %d, %s' % (sensor, i, rec), flush=True)
            return i, rec
    ctx['search'][sensor] = dict(frames_looked_at=looked, stride=stride, cars_passing_1_and_2=n_geom,
                                 cars_checked_for_occlusion=len(tried), failed=fail)
    raise AssertionError('no %s frame passes; failures: %s' % (sensor, fail))


def picker(sensor, ctx, **kw):
    return lambda n, boxes_of, cloud_of, names=None: pick_preceding(sensor, ctx, n, boxes_of, cloud_of, names, **kw)


def run_kitti(ctx):
    sp.sensor_kitti(ctx, crop=False, pick=picker('kitti', ctx))


def run_waymo(ctx):
    sp._waymo(ctx, 'waymo', picker('waymo', ctx))


def run_lyft64(ctx):
    sp._lyft(ctx, 'lyft64', picker('lyft64', ctx))


def run_lyft40(ctx):
    sp._lyft(ctx, 'lyft40', picker('lyft40', ctx))


def run_nuscenes(ctx):
    sp.sensor_nuscenes(ctx, picker('nuscenes', ctx, keep=lambda name: name.startswith('n008')))     # Boston


def run_pandaset(ctx):
    cfg = fx.load_cfg(sp.runs_of('pandargt')['oracle'][0])
    blk = cfg.DATA_CONFIG
    gt = fx.build(cfg, blk, True, ctx['logger'])
    origin = fx.pandargt_origin(blk) - fx.shift_of(blk)
    where = {fx.pandaset_key(x): n for n, x in enumerate(gt.pandaset_infos)}
    full = fx.load_cfg(sp.runs_of('pandar64')['oracle'][0])
    keys = [fx.pandaset_key(x) for x in fx.build(full, full.DATA_CONFIG, True, ctx['logger']).pandaset_infos]

    def also(i, box):
        info = gt.pandaset_infos[where[keys[i]]]
        boxes = np.asarray(gt._get_annotations(info, gt._get_pose(info))[0], dtype=np.float64)
        d = np.linalg.norm(boxes[:, :3] - np.asarray(box)[:3], axis=1) if len(boxes) else np.array([np.inf])
        k = int(np.argmin(d))
        if d[k] > 0.05:
            return 'the car is not in PandarGT\'s labels', None
        why, v = visible(lambda: gt._get_lidar_points(info, gt._get_pose(info)), boxes, k, origin, SEARCH['pandar64'][2])
        ahead, left, dh = placement(boxes[k:k + 1], origin, 0.0)
        return (None if why is None else 'PandarGT: ' + why), dict(
            box=[round(float(x), 4) for x in boxes[k][:7]], ahead_m=round(float(ahead[0]), 2), left_m=round(float(left[0]), 2),
            heading_diff_deg=round(float(dh[0]), 1), **v)
    sp.sensor_pandar64(ctx, picker('pandar64', ctx, also=also))
    gc.collect()
    sp.sensor_pandargt(ctx)


def file_of(sensor, role):
    return '%s_%s%s' % (sensor, role, '_full' if sensor == 'kitti' else '')


def finish(out, sensor, rec, min_points):
    """From the written files: the row of B in the recorded file's gt_boxes, the conditions measured again on that file (all
    its labelled boxes are the model's classes only), and B's points in each view."""
    with np.load(out / ('%s.npz' % file_of(sensor, 'oracle'))) as z:
        pts, boxes, origin = z['points'], np.asarray(z['gt_boxes'], dtype=np.float64), np.asarray(z['origin'], np.float64)
    # rec's box is unshifted; SHIFT_COOR acts on z here, so x, y identify the row
    d = np.hypot(*(boxes[:, :2] - np.array(rec['box'][:2])).T)
    k = int(np.argmin(d))
    assert d[k] < 0.02, '%s: the picked car is not in the recorded file\'s gt_boxes (nearest %.2f m)' % (sensor, d[k])
    why, v = visible(pts, boxes[:, :7], k, origin, min_points)
    ahead, left, dh = placement(boxes[k:k + 1, :7], origin, fx.forward_yaw_deg(sensor))
    r = dict(gt_boxes_row=k, passes_on_the_file=why is None, fails=why,
             ahead_m=round(float(ahead[0]), 2), left_m=round(float(left[0]), 2), heading_diff_deg=round(float(dh[0]), 1), **v)
    r['points_inside_by_view'] = {}
    for role in sp.runs_of(sensor):
        with np.load(out / ('%s.npz' % file_of(sensor, role))) as z:
            r['points_inside_by_view'][role] = sp.points_in_box(z['points'], boxes[k])
    return r


def render(out, sensor, title, row, png, half=20.0):
    """The views of one sensor in a window of azimuth about the picked car, its points in orange."""
    plt = fx._plt()
    roles = list(sp.runs_of(sensor))
    fig, axes = plt.subplots(1, len(roles), figsize=(6.2 * len(roles), 4.2), squeeze=False)
    with np.load(out / ('%s.npz' % file_of(sensor, 'oracle'))) as z:
        box, o = np.asarray(z['gt_boxes'][row], np.float64), np.asarray(z['origin'], np.float64)
    lo, hi = azimuth_span(box, o)
    for ax, role in zip(axes[0], roles):
        with np.load(out / ('%s.npz' % file_of(sensor, role))) as z:
            p = np.asarray(z['points'], np.float64)
        az, el = fx.sensor_angles_deg(p, o)
        rel = wrap(az - (lo + hi) / 2)
        m = np.abs(rel) <= half
        inb = np.array([sp.points_in_box(q[None], box) for q in p[m]], dtype=bool)
        ax.scatter(rel[m][~inb], el[m][~inb], s=2, c='#8a8a8a', linewidths=0)
        ax.scatter(rel[m][inb], el[m][inb], s=4, c='#d95f02', linewidths=0)
        ax.set_xlim(half, -half)
        ax.set_title('%s | %d points, %d in the car' % (role, len(p), inb.sum()), fontsize=9, loc='left')
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def write_readme(out, m):
    L = ['# One frame per sensor with an unoccluded preceding car, 27 December 2026', '',
         'Written by `ST3D/tools/analysis/fig_example_preceding_car_dump.py` at ST3D `%s`. ANALYSIS only: the labels pick frames '
         'for a figure. Arrays, axes, loaders, runs and jobs as in `../README.md` (Waymo, Pandar64 and nuScenes: '
         '`%s/README.md`).' % (m['commit'], sp.LEGACY), '', '## Rule', '', '```', __doc__.split('PandaSet: one')[0].split(
             'The picked car')[1].strip(), '```', '',
         'BANDS %s m, LATERAL %g m, HEADING %g deg, MARGIN %g deg, NEARER %g m, SHARE %g, CAR_LENGTH %s m. Distances are from '
         'the sensor origin. (Car names, stride, MIN_POINTS): %s.' % (
             BANDS, LATERAL, HEADING, MARGIN, NEARER, SHARE, CAR_LENGTH,
             {k: (sorted(v[0]),) + v[1:] for k, v in SEARCH.items()}), '', '## Status', '']
    L += ['- %s: %s' % kv for kv in m['status'].items()]
    L += ['', '## Picked cars (measured on the recorded files)', '',
          '| sensor | frame | row in gt_boxes | ahead (m) | left (m) | heading (deg) | share nearer | points inside: recorded / '
          'scan pattern / random |', '|---|---|---|---|---|---|---|---|']
    for s, r in m['cars'].items():
        L.append('| %s | `%s` | %d | %.2f | %.2f | %.1f | %.4f of %d | %s |' % (
            s, m['frames'][s], r['gt_boxes_row'], r['ahead_m'], r['left_m'], r['heading_diff_deg'], r['share_nearer'],
            r['points_in_footprint'], ' / '.join(str(v) for v in r['points_inside_by_view'].values())))
    L += ['', '## Search', '']
    L += ['- %s: %s' % kv for kv in m['search'].items()]
    L += ['', '## Files', '', '| file | what | points | in the voxel grid | boxes | config |', '|---|---|---|---|---|---|']
    L += ['| `%s` | %s, %s | %d | %d | %d | `%s` |' % (f['file'], f['dataset'], f['what'], f['points'], f['points_in_grid'],
                                                    f['gt_boxes'], f['config']) for f in m['files']]
    L += ['', '- **KITTI**: full scans (camera crop off). The runs of the manuscript\'s Table 3 train on the camera\'s view of '
          'these clouds.', '- **nuScenes**: the target view (evaluation mode, TRAIN split, one sweep); nothing is downsampled.',
          '- Previews: `preview/<sensor>.png`, 40 deg of azimuth about the car, its points in orange.']
    (out / 'README.md').write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=sp.LEGACY + '/scan_pattern_20261227/preceding_car')
    ap.add_argument('--sensors', nargs='+', default=ORDER, choices=ORDER)
    ap.add_argument('--calib_frames', type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    (out / 'preview').mkdir(parents=True, exist_ok=True)
    os.chdir(fx.TOOLS)
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    head = subprocess.run(['git', '-C', str(fx.TOOLS.parent), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip()
    ctx = dict(out=out, logger=common_utils.create_logger(), files=[], counts={}, calibration={}, checks={}, frames={},
               picked={}, search={}, calib_frames=a.calib_frames, class_names=['Car', 'Pedestrian', 'Cyclist'])
    status, cars = {}, {}
    for s in a.sensors:
        print('[dump] ======== %s' % s, flush=True)
        try:
            globals()['run_%s' % s](ctx)
            for v in (['pandar64', 'pandargt'] if s == 'pandaset' else [s]):
                cars[v] = finish(out, v, ctx['picked'][v], SEARCH.get(v, SEARCH['pandar64'])[2])
                render(out, v, '%s | %s' % (sp.RUNS[v][0], ctx['frames'][v]), cars[v]['gt_boxes_row'],
                       out / 'preview' / ('%s.png' % v))
            status[s] = 'ok'
        except Exception as e:
            traceback.print_exc()
            status[s] = 'FAILED: %s: %s' % (type(e).__name__, e)
        gc.collect()
    m = dict(commit=head, seed=fx.SEED, status=status, frames=ctx['frames'], cars=cars, picked=ctx['picked'],
             search=ctx['search'], counts=ctx['counts'], checks=ctx['checks'], calibration=ctx['calibration'],
             files=ctx['files'])
    mf = out / 'manifest.json'
    if mf.exists():
        m = sp.merge(json.loads(mf.read_text()), m)
    mf.write_text(json.dumps(m, indent=1, default=str))
    write_readme(out, m)
    print(json.dumps(dict(status=status, frames=ctx['frames'], cars=cars, search=ctx['search']), indent=1, default=str),
          flush=True)
    return 0 if all(v == 'ok' for v in status.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
