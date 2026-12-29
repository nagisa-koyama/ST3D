"""Range views and beam statistics of W->L_40 beside W->N (user 2026-12-28: "The fourth pair of the table, W->L40, does not
repeat it. この理由を調べたい。Fig 3のようなrange imageをW->L40で作ってほしい"). ANALYSIS only, CPU only: labels pick frames and
delimit cars, and nothing here chooses a value of a method. Drawn by w2l40_range_views_fig.py.

One part per Slurm job, from ST3D/tools inside the container:
    python analysis/w2l40_range_views_dump.py --part l40src|nsrc|lyft|nus --out /home/koyama/data/w2l40_views [--frames 200]

  l40src  Waymo TRAIN views of item 146: TOP as recorded, downsampled to Lyft-40's scan pattern (41865's source) and at
          random to equal density (41867's source, calibrated on 1,000 frames as train.py does).
  nsrc    the same for nuScenes' scan pattern (27807's source) and its random control (31823's source).
  lyft    Lyft-40 TRAIN frames (41865's target view) with the car pseudo-labels of the teacher 41865 (item 162's cuts).
  nus     the nuScenes TRAIN frame of the manuscript's Fig. 3 (N1) with the car pseudo-labels of the teacher 27807.

Example frames (npz): Waymo = the frames W0-W5 of /home/koyama/data/fig_rule_scenes_20261227 that the source loader lists.
Lyft-40 = the rule of the manuscript's fig_rule_scenes_dump.py (imported from there, unchanged).

Statistics (json) on --frames strided TRAIN frames, per labelled car 3.5-5.5 m long (its lowest 0.2 m left out as road) in
bins of range: points, laser lines with a point on the car, layers of 0.15 m and voxels (0.1, 0.1, 0.15 m, the detector's) that
hold a point. All Waymo views use the same cars (at least 5 recorded TOP points), an emptied car counts as zero.
"""
import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_example_clouds_dump as fx  # noqa: E402

SCENES = '/home/koyama/data/fig_rule_scenes_20261227'
MANUSCRIPT_SCRIPTS = '/home/koyama/code/paper_lidar2lidar_detection/draft_20261102/scripts'
I146 = 'cfgs/da-ieee-access-analysis/item146/centerpoint-item146-w2lyft40-%s.yaml'
SOURCES = {'l40src': dict(scanpattern=I146 % 'lattice', random=I146 % 'eqdensity'),
           'nsrc': dict(scanpattern=fx.CFG['w2n_lat'], random=fx.CFG['w2n_den'])}
PL = dict(lyft='/home/koyama/data/item162/cuts/ps_label_e0_cut.pkl',
          nus='/home/koyama/data/pseudo_labels/87h61vfd_ep7_cuts/ps_label_e0_cut.pkl')
VOXEL = (0.1, 0.1, 0.15)
BINS = [(5, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 70)]
ROAD, CAR_LENGTH, MIN_REC = 0.20, (3.5, 5.5), 5


def on_car(xyz, box):
    """Points inside the box without its lowest ROAD m."""
    q = np.asarray(xyz, dtype=np.float64)[:, :3] - np.asarray(box[:3], dtype=np.float64)
    c, s = np.cos(box[6]), np.sin(box[6])
    u, v = q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c
    return (np.abs(u) <= box[3] / 2) & (np.abs(v) <= box[4] / 2) & (q[:, 2] <= box[5] / 2) & (q[:, 2] >= -box[5] / 2 + ROAD)


def car_stats(xyz, line, box):
    """[points, lines, layers, voxels] of one car."""
    m = on_car(xyz, box)
    if not m.any():
        return [0, 0, 0, 0]
    v = np.floor(np.asarray(xyz, dtype=np.float64)[m, :3] / VOXEL).astype(np.int64)
    ln = np.asarray(line)[m]
    return [int(m.sum()), int(len(np.unique(ln[ln >= 0]))), int(len(np.unique(v[:, 2]))), int(len(np.unique(v, axis=0)))]


def strided(n, k):
    return [int(x) for x in np.linspace(0, n - 1, min(n, k)).astype(int)]


def sample(ds, i, seed):
    """fx.sample with a seed per frame, so that the pattern's random phase differs from frame to frame."""
    from pcdet.datasets.point_calibration import _augmentation_off
    np.random.seed(seed)
    with _augmentation_off(ds):
        d = ds[i]
    return d[0] if isinstance(d, tuple) else d


def cars_of(boxes, names, car_names):
    b = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1)[:, :7]
    return b[np.isin(np.asarray(names)[:len(b)], list(car_names)) & (b[:, 3] >= CAR_LENGTH[0]) & (b[:, 3] <= CAR_LENGTH[1])]


def do_source(ctx, part, n_frames):
    roles = SOURCES[part]
    full, cfgs = fx.load_cfg(fx.CFG['waymo_full']), {r: fx.load_cfg(p) for r, p in roles.items()}
    assert fx.config_diff(cfgs['scanpattern'].DATA_CONFIG, full.DATA_CONFIG) == ['RING_PATTERN']
    assert cfgs['random'].DATA_CONFIG.HIST_DIST_REFERENCE_CFG == roles['scanpattern'], 'the reference is the scan-pattern run'
    rp = cfgs['scanpattern'].DATA_CONFIG.RING_PATTERN
    ds = {'recorded': fx.build(full, full.DATA_CONFIG, True, ctx['logger'])}
    ds.update({r: fx.build(c, c.DATA_CONFIG, True, ctx['logger']) for r, c in cfgs.items()})
    ids = [x['frame_id'] for x in ds['recorded'].infos]
    for r in roles:
        assert [x['frame_id'] for x in ds[r].infos] == ids
    np.random.seed(fx.SEED)
    ctx['calibration'], _ = fx.install_calibration(ctx, cfgs['random'], ds['random'])
    shift = fx.shift_of(full.DATA_CONFIG)

    def view(role, i, seed, stored, line, lidar):
        d = dict(sample(ds[role], i, seed))
        fx.check_frame(d, ids[i])
        xyz = np.asarray(d['points'])[:, :3]
        li = fx.match_values(stored, lidar, xyz)
        if role == 'recorded':                      # the TOP LiDAR alone, which both downsamplings use
            d['points'] = np.asarray(d['points'])[li == 0]
            xyz = xyz[li == 0]
        else:
            assert (li == 0).all()
        return d, fx.match_values(stored, line, xyz)
    kept = []
    for n, p in enumerate(json.load(open(SCENES + '/manifest_waymo.json'))['waymo']):
        if p['frame'] not in ids:
            print('[scene] W%d %s is not a frame of the source loader' % (n, p['frame']), flush=True)
            continue
        i = ids.index(p['frame'])
        stored, line, lidar, origin = fx.waymo_stored(ds['recorded'], ds['recorded'].infos[i], rp.TOP_CALIB)
        for role in (['recorded'] if part == 'l40src' else []) + list(roles):
            d, ln = view(role, i, fx.SEED, stored, line, lidar)
            name = 'W%d_waymo_%s' % (n, role if role == 'recorded' else {'l40src': 'L40', 'nsrc': 'N'}[part] + role)
            fx.save(ctx, name, d, dict(line=ln.astype(np.int16), centre_deg=np.asarray(p['centre_deg'])),
                    dict(dataset='Waymo', split='train', config=roles.get(role, fx.CFG['waymo_full'])), p['frame'], origin)
        kept.append(n)
    rows = []
    for i in strided(len(ids), n_frames):
        info = ds['recorded'].infos[i]
        stored, line, lidar, origin = fx.waymo_stored(ds['recorded'], info, rp.TOP_CALIB)
        cars = cars_of(info['annos']['gt_boxes_lidar'], info['annos']['name'], {'Vehicle', 'Car'})
        cars[:, :3] += shift
        views = {r: view(r, i, 1000 + i, stored, line, lidar) for r in ds}
        for b in cars:
            s = {r: car_stats(d['points'], ln, b) for r, (d, ln) in views.items()}
            if s['recorded'][0] >= MIN_REC:
                rows.append(dict(frame=i, range=float(np.hypot(b[0] - origin[0], b[1] - origin[1])), **s))
        ctx['frame_counts'].append({r: [int(len(d['points'])), int(len(np.unique(ln[ln >= 0])))] for r, (d, ln) in views.items()})
    return dict(rows=rows, scenes=kept, roles=list(ds))


def target_view(cfg_path, ctx):
    from pcdet.datasets import point_calibration as pcal
    c = fx.load_cfg(cfg_path)
    tcfg, split = pcal.calibration_target_config(c.DATA_CONFIG_TAR)
    assert split == 'train' and int(tcfg.get('MAX_SWEEPS', 1)) == 1
    return fx.build(c, tcfg, False, ctx['logger']), tcfg


def pseudo_cars(entry):
    g = np.asarray(entry['gt_boxes'], dtype=np.float64).reshape(len(entry['gt_boxes']), -1)
    return g[g[:, 7] == 1]


def do_lyft(ctx, n_frames):
    from pcdet.datasets.lyft import lyft_ring_pattern
    sys.path.insert(0, MANUSCRIPT_SCRIPTS)
    import fig_rule_scenes_dump as fr
    ds, tcfg = target_view(I146 % 'lattice', ctx)
    cache = lyft_ring_pattern.load_ring_cache('/home/koyama/data/lyft_rings/v2_40beam/rings_v2_40beam.pkl')
    cache = {k: v for k, v in cache.items() if len(v['counts']) == 40}
    with open(PL['lyft'], 'rb') as f:
        pl = pickle.load(f)
    name, shift = [Path(x['lidar_path']).stem for x in ds.infos], fx.shift_of(tcfg)
    key = {n: next((k for k in (n, n + '.bin') if k in pl), None) for n in name}
    print('[lyft] %d frames, %d with pseudo-labels, %d in the ring cache' % (
        len(name), sum(v is not None for v in key.values()), sum(n in cache for n in name)), flush=True)

    def raw(i):
        return ds.get_lidar_with_sweeps(i, max_sweeps=1)

    def shifted_box(b):                               # the pseudo-labels are in the loader frame, the infos' boxes are not
        return np.concatenate([np.asarray(b[:3]) + shift, b[3:]])

    def has(i, b):
        g = pseudo_cars(pl[key[name[i]]])
        s = shifted_box(b)
        return bool(len(g)) and float(np.hypot(g[:, 0] - s[0], g[:, 1] - s[1]).min()) <= 1.0

    def lines(i, pts):
        e = cache[name[i]]
        lyft_ring_pattern.check_entry(name[i], e, raw(i), 40)
        st = fx.shifted(raw(i), tcfg)
        ln = fx.rank_lines_by_elevation(lyft_ring_pattern.ring_ids(e['counts']), fx.sensor_angles_deg(st, shift)[1])
        return fx.match_values(st, ln, np.asarray(pts)[:, :3])
    picks = fr.search('lyft40', len(name), lambda i: ds.infos[i].get('scene_name', name[i].split('_lidar')[0]),
                      lambda i: (ds.infos[i]['gt_boxes'], ds.infos[i]['gt_names'], (0.0, 0.0, 0.0)), raw, {'car'}, 100, 5,
                      frame_ok=lambda i: name[i] in cache and key[name[i]] is not None, car_ok=has)
    for n, p in enumerate(picks):
        i = p['index']
        p['frame'] = name[i]
        d = sample(ds, i, fx.SEED)
        fx.save(ctx, 'L%d_lyft40_target' % n, d, dict(line=lines(i, d['points']).astype(np.int16), centre_deg=np.asarray(p['centre_deg']),
                                                     pseudo_labels=pseudo_cars(pl[key[name[i]]])),
                dict(dataset='Lyft-40', split='train', config=I146 % 'lattice' + ' (DATA_CONFIG_TAR)'), name[i], shift)
    rows = []
    for i in strided(len(name), n_frames):
        if name[i] not in cache:
            continue
        d = sample(ds, i, 1000 + i)
        ln = lines(i, d['points'])
        for b in cars_of(ds.infos[i]['gt_boxes'], ds.infos[i]['gt_names'], {'car'}):
            s = car_stats(d['points'], ln, shifted_box(b))
            if s[0] >= 1:
                rows.append(dict(frame=i, range=float(np.hypot(b[0], b[1])), recorded=s))
        ctx['frame_counts'].append(dict(recorded=[int(len(ln)), int(len(np.unique(ln)))]))
    return dict(rows=rows, picks=picks, roles=['recorded'])


def do_nus(ctx, n_frames):
    ds, tcfg = target_view(fx.CFG['w2n_lat'], ctx)
    shift = fx.shift_of(tcfg)
    p = json.load(open(SCENES + '/manifest_nuscenes.json'))['nuscenes'][1]
    i = [x['token'] for x in ds.infos].index(p['token'])
    with open(PL['nus'], 'rb') as f:
        pl = pickle.load(f)

    def lines(i, pts):
        st, ln = fx.nus_keyframe_lines(ds, i)
        return fx.match_values(fx.shifted(st, tcfg), ln, np.asarray(pts)[:, :3])
    d = sample(ds, i, fx.SEED)
    k = next(k for k in (p['frame'], p['frame'] + '.bin', p['token']) if k in pl)
    fx.save(ctx, 'N1_nuscenes_target', d, dict(line=lines(i, d['points']).astype(np.int16), centre_deg=np.asarray(p['centre_deg']),
                                              pseudo_labels=pseudo_cars(pl[k])),
            dict(dataset='nuScenes', split='train', config=fx.CFG['w2n_lat'] + ' (DATA_CONFIG_TAR)'), p['frame'], shift)
    rows = []
    for i in strided(len(ds.infos), n_frames):
        d = sample(ds, i, 1000 + i)
        ln = lines(i, d['points'])
        for b in cars_of(ds.infos[i]['gt_boxes'], ds.infos[i]['gt_names'], {'car'}):
            b = b.copy()
            b[:3] += shift
            s = car_stats(d['points'], ln, b)
            if s[0] >= 1:
                rows.append(dict(frame=i, range=float(np.hypot(b[0], b[1])), recorded=s))
        ctx['frame_counts'].append(dict(recorded=[int(len(ln)), int(len(np.unique(ln)))]))
    return dict(rows=rows, roles=['recorded'])


def summary(rows, roles):
    out = {}
    for lo, hi in BINS:
        g = [r for r in rows if lo <= r['range'] < hi]
        out['%d-%d' % (lo, hi)] = dict(cars=len(g), **{r: dict(zip(('points', 'lines', 'layers', 'voxels'), np.round(np.mean(
            [x[r] for x in g], axis=0), 2).tolist())) for r in roles} if g else {})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', required=True, choices=['l40src', 'nsrc', 'lyft', 'nus'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--calib_frames', type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(fx.TOOLS)
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    head = subprocess.run(['git', '-C', str(fx.TOOLS.parent), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    ctx = dict(out=out, logger=common_utils.create_logger(), files=[], calib_frames=a.calib_frames, calibration=None, frame_counts=[],
               class_names=['Car', 'Pedestrian', 'Cyclist'])
    r = do_source(ctx, a.part, a.frames) if a.part in SOURCES else dict(lyft=do_lyft, nus=do_nus)[a.part](ctx, a.frames)
    r.update(part=a.part, st3d_commit=head, frames=a.frames, calibration=ctx['calibration'], files=ctx['files'],
             frame_mean={k: np.mean([c[k] for c in ctx['frame_counts']], axis=0).round(1).tolist() for k in r['roles']},
             summary=summary(r['rows'], r['roles']))
    (out / ('%s.json' % a.part)).write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r[k] for k in ('part', 'frame_mean', 'summary')}, indent=1), flush=True)
    gc.collect()


if __name__ == '__main__':
    main()
