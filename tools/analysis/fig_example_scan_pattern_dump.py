"""Example clouds for a figure of the scan-pattern swap (paper session's request, 2026-12-27): one training frame per target
sensor as the scan-pattern run (h^lat) and as the random-downsampling run (h^eq) of the manuscript's factor analysis load it.
ANALYSIS only: it reads the loaders, never trains, and no training code imports it. It adds to fig_example_clouds_dump.py's
export of 2026-12-06 (same frames, same arrays, same helpers): Waymo and Pandar64 are complete there; here are KITTI (cropped
to the camera's view, as the manuscript's KITTI rows are since item 133 F), PandaSet-GT, Lyft-64 and Lyft-40.

From ST3D/tools inside the container (CPU; the calibrations of the two Lyft random-downsampling rows take most of the time):
    python analysis/fig_example_scan_pattern_dump.py --out /home/koyama/data/fig_examples/scan_pattern_20261227
    python analysis/fig_example_scan_pattern_dump.py --out ... --previews_only

Every cloud is the LOADER's training-mode output for one frame, augmentation OFF, np.random seeded with 666 before the sample,
in the loader frame (SHIFT_COOR applied). Each thinned cloud is matched point by point (1 mm) to the stored frame, so a file
that is written is a subset of its stored frame.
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
import fig_example_clouds_dump as fx  # noqa: E402

BASE = 'cfgs/da-ieee-access-analysis/'
LEGACY = '/home/koyama/data/fig_examples'
# sensor -> (title, frame, [(role, config, [(job, seed, W&B run)], frozen commits)]). Roles: oracle, scanpattern, random.
RUNS = {
    'kitti': ('KITTI, cropped to the camera\'s view', '000513', [
        ('oracle', BASE + 'item133/centerpoint-item133-f-kitti-fovcrop-o.yaml',
         [(40943, 666, 'b6sji31y'), (40947, 667, '7tx695jz'), (41023, 668, 'ntlsg550')], '1b00839 / 1b00839 / ae1b61d'),
        ('scanpattern', BASE + 'item133/centerpoint-item133-f-kitti-fovcrop-p.yaml',
         [(40944, 666, '38cqif04'), (40948, 667, 'r9kjfhnl'), (41024, 668, 'knytw83g')], '1b00839 / 1b00839 / ae1b61d'),
        ('random', BASE + 'item133/centerpoint-item133-f-kitti-fovcrop-l.yaml',
         [(40945, 666, 'nklyj5tt'), (40949, 667, 'gtlcqv1j'), (41025, 668, 'icki9mhc')], '1b00839 / 1b00839 / ae1b61d')]),
    'pandargt': ('PandaSet-GT (PandarGT)', '014/25', [
        ('oracle', 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml', [(29328, 666, 'tmjprck9')], 'ea6d560'),
        ('scanpattern', BASE + 'item73/centerpoint-item73-p-lattice.yaml',
         [(37743, 666, 'dycw1zus'), (37857, 667, 's9hftnrx')], '38edf90 / 156fd35'),
        ('random', BASE + 'item73/centerpoint-item73-l-latcount.yaml',
         [(37748, 666, '1lu4kp5j'), (37861, 667, 'mxro9l4s')], '38edf90 / 156fd35')]),
    'lyft64': ('Lyft-64', 'host-a101_lidar1_1242583754502646806', [
        ('oracle', BASE + 'factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml', [(31976, 666, 'rqey6sjv')], 'c444b9d'),
        ('scanpattern', BASE + 'factorswap-lyft64/centerpoint-factorswap-lyft64-p-ringpattern.yaml',
         [(39935, 666, '4riro9um'), (39939, 667, '83rbwum2')], '4951d4e'),
        ('random', BASE + 'factorswap-lyft64/centerpoint-factorswap-lyft64-l-latcount.yaml',
         [(39937, 666, 'sneuexoc'), (39941, 667, 'lxmo6jal')], '4951d4e')]),
    'lyft40': ('Lyft-40', 'host-a017_lidar1_1236118886901125926', [
        ('oracle', BASE + 'factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml', [(31978, 666, '1r0c9h3f')], 'c444b9d'),
        ('scanpattern', 'cfgs/da-ieee-access/centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml',
         [(30312, 666, 'wvzuo8eu'), (30363, 667, 'h4p4rgmz')], 'c7c3e88 / 7989c37'),
        ('random', 'cfgs/da-ieee-access/centerpoint-global-recount-latcount-lyft40-lyft2nuscenes.yaml',
         [(32273, 666, '7oq3v4nf'), (32274, 667, 'z0ivxowd')], '7ba620e')]),
    'waymo': ('Waymo, TOP lidar', None, [       # the 6 December files hold its first frame; None = picked by the caller
        ('oracle', fx.CFG['waymo_full'], [], ''),
        ('scanpattern', fx.CFG['w2n_lat'], [(27807, 666, '87h61vfd')], 'b3c3eec'),
        ('random', fx.CFG['w2n_den'], [(31823, 666, '06mp9qfk')], '7d5e0c4')]),
    'pandar64': ('PandaSet-64 (Pandar64)', None, [       # likewise
        ('oracle', fx.CFG['ps_full'], [], ''),
        ('scanpattern', fx.CFG['ps2n_lat'], [(28034, 666, 'lf9c36yn')], '34db697'),
        ('random', fx.CFG['ps2n_den'], [(31539, 666, 'li7j89q6')], '0f38b7d')]),
    'nuscenes': ('nuScenes-32, target view, single sweep', None, [('oracle', fx.CFG['w2n_den'], [], '')]),
}
# A second frame of a sensor, picked so that a car stands near it (the paper session's addition of the same day; labels are
# read for a figure, not for a method): sensor name -> (the RUNS entry it uses, rmin, rmax in m from the sensor).
NEAR = {'waymonear': ('waymo', 9.0, 13.0), 'lyft64near': ('lyft64', 8.0, 13.0)}
NEAR_MIN_POINTS = 1000                  # points of the recorded cloud (Waymo: TOP) inside that car's box
CAR_LENGTH = (3.5, 5.5)                 # m; keeps vans' and trucks' boxes out of the pick
DEFAULT = ['kitti', 'pandargt', 'lyft64', 'lyft40']
ROLE_TEXT = {'oracle': 'the target\'s own training frame', 'scanpattern': 'downsampled to nuScenes-32\'s scan pattern (h^lat)',
             'random': 'random downsampling to the same points per range bin (h^eq)'}


def in_grid(points, pc_range):
    p, r = np.asarray(points)[:, :3], np.asarray(pc_range, dtype=np.float64)
    return int(np.all((p >= r[:3]) & (p <= r[3:]), axis=1).sum())


def base_of(sensor):
    return NEAR[sensor][0] if sensor in NEAR else sensor


def runs_of(sensor):
    return {role: (cfg, jobs, frozen) for role, cfg, jobs, frozen in RUNS[base_of(sensor)][2]}


def points_in_box(xyz, box):
    """Number of points inside one (x, y, z, dx, dy, dz, heading) box, z the box centre."""
    p = np.asarray(xyz, dtype=np.float64)[:, :3] - np.asarray(box[:3], dtype=np.float64)
    c, s = np.cos(float(box[6])), np.sin(float(box[6]))
    u, v = p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c
    return int(((np.abs(u) <= box[3] / 2) & (np.abs(v) <= box[4] / 2) & (np.abs(p[:, 2]) <= box[5] / 2)).sum())


def near_cars(boxes, names, car_names, sensor_xy, rmin, rmax):
    """Row indices of the car-length boxes named in `car_names` centred rmin..rmax m from the sensor, nearest first."""
    if not len(boxes):
        return []
    b = np.asarray(boxes, dtype=np.float64).reshape(len(boxes), -1)
    r = np.hypot(b[:, 0] - sensor_xy[0], b[:, 1] - sensor_xy[1])
    ok = np.isin(np.asarray(names)[:len(b)], list(car_names)) & (r >= rmin) & (r <= rmax) \
        & (b[:, 3] >= CAR_LENGTH[0]) & (b[:, 3] <= CAR_LENGTH[1])
    idx = np.nonzero(ok)[0]
    return [int(i) for i in idx[np.argsort(r[idx], kind='stable')]]


def pick_near(sensor, n_frames, boxes_of, cloud_of, car_names, stride=25):
    """First frame, in steps of `stride`, with a car in the sensor's NEAR range that holds NEAR_MIN_POINTS points.
    boxes_of(i) -> (boxes, names, sensor origin), unshifted; cloud_of(i) -> points in the frame of the boxes."""
    _, rmin, rmax = NEAR[sensor]
    for i in range(0, n_frames, stride):
        boxes, names, xy = boxes_of(i)
        cand = near_cars(boxes, names, car_names, xy, rmin, rmax)
        if not cand:
            continue
        xyz = cloud_of(i)
        for k in cand:
            n = points_in_box(xyz, boxes[k])
            if n >= NEAR_MIN_POINTS:
                d = np.asarray(boxes[k][:2], dtype=np.float64) - np.asarray(xy, dtype=np.float64)[:2]
                return i, dict(box=[round(float(v), 3) for v in boxes[k][:7]], range_m=round(float(np.hypot(*d)), 2),
                               bearing_deg=round(float(np.degrees(np.arctan2(d[1], d[0]))), 1), points_recorded=n)
    raise AssertionError('no %s TRAIN frame with a car at %g-%g m holding %d points' % (sensor, rmin, rmax, NEAR_MIN_POINTS))


def car_points(ctx, sensor, role, xyz, shift):
    """Record how many points of the picked car's box this view keeps."""
    if sensor in ctx['picked']:
        box = np.array(ctx['picked'][sensor]['box'])
        box[:3] += shift
        ctx['counts'][sensor][role]['points_in_picked_car'] = points_in_box(xyz, box)


def dump(ctx, sensor, role, ds, index, stored, origin, line=None, extra_meta=None, keep=None, suffix=''):
    """One role of one sensor: sample, check the subset at 1 mm, save. `line` is per stored point;
    `keep(xyz)` drops points of the sample before saving (Waymo: the side lidars); `suffix` names a second version of the
    role's file (KITTI before its crop). Returns the points."""
    title, frame = RUNS[base_of(sensor)][0], ctx['frames'].get(sensor, RUNS[base_of(sensor)][1])
    cfg, jobs, frozen = runs_of(sensor)[role]
    panda = sensor.startswith('pandar')
    d = fx.pandaset_sample(ds, index) if panda else fx.sample(ds, index)
    if not panda:
        fx.check_frame(d, frame)
    if keep is not None:
        d = dict(d, points=np.asarray(d['points'])[keep(np.asarray(d['points'])[:, :3])])
    xyz = np.asarray(d['points'])[:, :3]
    got = fx.match_values(stored, np.zeros(len(stored), np.int16) if line is None else line, xyz)
    extra = {} if line is None else dict(line=got.astype(np.int16))
    meta = dict(dataset='KITTI, the full scan before the crop' if suffix else title, split='train', role=role + suffix, what=ROLE_TEXT[role], config=cfg, frozen=frozen,
                jobs=[dict(job=j, seed=s, wandb='https://wandb.ai/nagisa/st3d/runs/%s' % w) for j, s, w in jobs],
                points_in_grid=in_grid(xyz, ds.point_cloud_range), **(extra_meta or {}))
    fx.save(ctx, '%s_%s%s' % (sensor, role, suffix), d, extra, meta, frame, origin)
    ctx['counts'].setdefault(sensor, {})[role + suffix] = dict(points=len(xyz), in_grid=meta['points_in_grid'],
                                                      lines=None if line is None else int(len(np.unique(got))))
    return xyz


def same_cloud(a, b, tol=2e-3):
    """Same number of points and every point of each cloud within `tol` m of one of the other (order ignored)."""
    from scipy.spatial import cKDTree
    a, b = np.asarray(a, dtype=np.float64)[:, :3], np.asarray(b, dtype=np.float64)[:, :3]
    if len(a) != len(b):
        return False
    return len(a) == 0 or bool(max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) <= tol)


def is_subset(a, b):
    """Every point of `a` is a point of `b` at 1 mm."""
    try:
        fx.match_values(b, np.zeros(len(b), np.int8), a)
        return True
    except ValueError:
        return False


def sensor_kitti(ctx, crop=True, pick=None):
    """The three runs' frame. crop=False switches the camera crop off and nothing else: kitti_dataset applies
    TRAIN_FACTOR_SWAP to the raw scan, with a draw seeded by the frame id, before it crops, so the full cloud is the one the
    run's training frame is cut from. `pick(n frames, boxes_of, cloud_of)` -> (index, record) chooses another frame."""
    from pcdet.datasets.kitti.kitti_rings import rings_from_order
    frame = RUNS['kitti'][1]
    stored = line = None
    for role, (path, _, _) in runs_of('kitti').items():
        cfg = fx.load_cfg(path)
        blk = cfg.DATA_CONFIG
        assert blk.FOV_POINTS_ONLY and blk.ALLOW_FOV_POINTS_ONLY and int(blk.get('MAX_SWEEPS', 1)) == 1
        assert (blk.get('TRAIN_FACTOR_SWAP', None) is None) == (role == 'oracle')
        blk.FOV_POINTS_ONLY = bool(crop)
        ds = fx.build(cfg, blk, True, ctx['logger'])
        ids = [str(x['point_cloud']['lidar_idx']) for x in ds.kitti_infos]
        if pick is not None and stored is None:
            def boxes_of(n):
                a = ds.kitti_infos[n]['annos']
                return a['gt_boxes_lidar'], a['name'][:len(a['gt_boxes_lidar'])], (0.0, 0.0, 0.0)
            i, ctx['picked']['kitti'] = pick(len(ids), boxes_of, lambda n: ds.get_lidar(ids[n]))
            frame = ctx['frames']['kitti'] = ids[i]
        i = ids.index(frame)
        if stored is None:
            raw = ds.get_lidar(frame)
            ring = rings_from_order(raw[:, :3])[0]
            stored, shift = fx.shifted(raw, blk), fx.shift_of(blk)
            line = fx.rank_lines_by_elevation(ring, fx.sensor_angles_deg(stored, shift)[1])
            ctx['checks']['kitti_rings'] = int(ring.max()) + 1
            assert ring.max() + 1 == 64, 'KITTI %s: %d rings from the stored order' % (frame, ring.max() + 1)
        assert np.allclose(shift, fx.shift_of(blk))
        xyz = dump(ctx, 'kitti', role, ds, i, stored, shift, line, suffix='' if crop else '_full',
                   extra_meta={} if crop else dict(crop='switched off for this file; the run trains on the camera\'s view'))
        car_points(ctx, 'kitti', role + ('' if crop else '_full'), xyz, shift)
        if not crop and frame == RUNS['kitti'][1]:
            with np.load(ctx['out'] / ('kitti_%s.npz' % role)) as z:
                ctx['checks']['kitti_%s_is_a_subset_of_its_full_cloud' % role] = is_subset(z['points'], xyz)
            if role == 'oracle':
                with np.load(Path(LEGACY) / 'N2K_kitti_reference.npz') as z:
                    ctx['checks']['kitti_oracle_full_equals_N2K_kitti_reference'] = bool(
                        str(z['frame_id']) == frame and same_cloud(xyz, z['points'] - z['origin'] + shift))
        del ds
        gc.collect()


def sensor_kittifull(ctx):
    sensor_kitti(ctx, crop=False)


def sensor_pandargt(ctx):
    from pcdet.datasets import lattice_swap
    frame = ctx['frames'].get('pandargt', RUNS['pandargt'][1])
    stored = lat = None
    for role, (path, _, _) in runs_of('pandargt').items():
        cfg = fx.load_cfg(path)
        blk = cfg.DATA_CONFIG
        assert int(blk.LIDAR_DEVICE) == 1 and (blk.get('TRAIN_FACTOR_SWAP', None) is None) == (role == 'oracle')
        ds = fx.build(cfg, blk, True, ctx['logger'])
        i = [fx.pandaset_key(x) for x in ds.pandaset_infos].index(frame)
        origin = fx.pandargt_origin(blk)
        if stored is None:
            info = ds.pandaset_infos[i]
            stored = fx.shifted(ds._get_lidar_points(info, ds._get_pose(info)), blk)
        line, extra = None, {}
        if role == 'scanpattern':
            lat = blk.TRAIN_FACTOR_SWAP.LATTICE_THIN
            assert np.allclose(np.asarray(lat.ORIGIN), origin, atol=2e-3), 'the config\'s sensor origin is the fitted one'
            k, _, _ = lattice_swap.lattice_geometry(stored, lat)
            line = k.astype(np.int16)
            extra = dict(line_is='index of nuScenes-32\'s line (0 = -30.67 deg, step 1.33 deg), not a PandarGT channel')
        xyz = dump(ctx, 'pandargt', role, ds, i, stored, origin, line, extra)
        car_points(ctx, 'pandargt', role, xyz, fx.shift_of(blk))
        if role == 'oracle' and frame == RUNS['pandargt'][1]:
            with np.load(Path(LEGACY) / 'Pf2Ps_pandargt_full.npz') as z:
                ctx['checks']['pandargt_oracle_equals_20261206_full'] = bool(
                    str(z['frame_id']) == frame and same_cloud(xyz, z['points'] - z['origin'] + origin))
        del ds
        gc.collect()


def _lyft(ctx, sensor, pick=None, lines_from='scanpattern'):
    from pcdet.datasets import point_calibration as pcal
    from pcdet.datasets.lyft import lyft_ring_pattern
    frame = RUNS[base_of(sensor)][1]
    roles = runs_of(sensor)
    stored = line = shift = None
    # the ring cache comes with the scan-pattern run's dataset, so that role is built first
    for role in [lines_from] + [r for r in roles if r != lines_from]:
        cfg = fx.load_cfg(roles[role][0])
        blk = pcal.source_data_config(cfg)
        assert int(blk.get('MAX_SWEEPS', 1)) == 1 and blk.get('TRAIN_FACTOR_SWAP', None) is None
        assert (blk.get('RING_PATTERN', None) is not None) == (role == 'scanpattern')
        ds = fx.build(cfg, blk, True, ctx['logger'])
        if pick is not None and stored is None:       # the scan-pattern run's dataset: its frame list, raw sensor frame
            i, ctx['picked'][sensor] = pick(len(ds.infos),
                                            lambda n: (ds.infos[n]['gt_boxes'], ds.infos[n]['gt_names'], (0.0, 0.0, 0.0)),
                                            lambda n: ds.get_lidar_with_sweeps(n, max_sweeps=1))
            frame = ctx['frames'][sensor] = Path(ds.infos[i]['lidar_path']).stem
        i = [Path(x['lidar_path']).stem for x in ds.infos].index(frame)
        if stored is None:
            raw = ds.get_lidar_with_sweeps(i, max_sweeps=1)
            entry = ds._ring_cache[frame]
            lyft_ring_pattern.check_entry(frame, entry, raw, int(blk.RING_PATTERN.N_RINGS))
            stored, shift = fx.shifted(raw, blk), fx.shift_of(blk)
            line = fx.rank_lines_by_elevation(lyft_ring_pattern.ring_ids(entry['counts']),
                                              fx.sensor_angles_deg(stored, shift)[1])
        assert np.allclose(shift, fx.shift_of(blk))
        extra = {}
        if role == 'random':
            np.random.seed(fx.SEED)
            assert blk.HIST_DIST_REFERENCE_CFG == roles['scanpattern'][0], 'the reference is the scan-pattern run'
            ctx['calibration'][sensor], _ = fx.install_calibration(ctx, cfg, ds)
            extra = dict(calibration=ctx['calibration'][sensor])
        xyz = dump(ctx, sensor, role, ds, i, stored, shift, line, extra)
        car_points(ctx, sensor, role, xyz, shift)
        if sensor == 'lyft40' and role == 'scanpattern' and frame == RUNS['lyft40'][1]:
            with np.load(Path(LEGACY) / 'L2N_lyft40_lattice.npz') as z:
                ctx['checks']['lyft40_scanpattern_equals_20261206'] = bool(same_cloud(xyz, z['points']))
        if sensor == 'lyft64' and role == 'oracle' and frame == RUNS['lyft64'][1]:
            with np.load(Path(LEGACY) / 'L2N_lyft64.npz') as z:
                ctx['checks']['lyft64_oracle_equals_20261206'] = bool(same_cloud(xyz, z['points'] - z['origin'] + shift))
        del ds
        gc.collect()


def sensor_lyft64(ctx):
    _lyft(ctx, 'lyft64')


def sensor_lyft40(ctx):
    _lyft(ctx, 'lyft40')


def near_picker(sensor, car_names, stride):
    return lambda n, boxes_of, cloud_of: pick_near(sensor, n, boxes_of, cloud_of, car_names, stride)


def sensor_lyft64near(ctx):
    _lyft(ctx, 'lyft64near', near_picker('lyft64near', {'car'}, 25))


def sensor_waymonear(ctx):
    _waymo(ctx, 'waymonear', near_picker('waymonear', {'Vehicle'}, 50))


def _waymo(ctx, sensor, pick):
    """Waymo's three TOP views of fig_example_clouds_dump.pair_w2n on the frame `pick` chooses."""
    roles = runs_of(sensor)
    cfgs = {r: fx.load_cfg(roles[r][0]) for r in roles}
    for c in cfgs.values():
        fx.assert_plain(c.DATA_CONFIG, ('TRAIN_FACTOR_SWAP', 'LIT_TRANSLATED', 'TRAIN_TOP_THIN', 'BEAM_DISTILL', 'BEAM_DROP'))
        assert int(c.DATA_CONFIG.get('MAX_SWEEPS', 1)) == 1, 'one Waymo frame expected'
    assert fx.config_diff(cfgs['scanpattern'].DATA_CONFIG, cfgs['oracle'].DATA_CONFIG) == ['RING_PATTERN']
    calib_path = cfgs['scanpattern'].DATA_CONFIG.RING_PATTERN.TOP_CALIB
    dss = {r: fx.build(cfgs[r], cfgs[r].DATA_CONFIG, True, ctx['logger']) for r in roles}
    ds, shift = dss['oracle'], fx.shift_of(cfgs['oracle'].DATA_CONFIG)
    top = {}

    def cloud_of(n):
        pts, line, lidar, origin = fx.waymo_stored(ds, ds.infos[n], calib_path)
        top.update(n=n, pts=pts, line=line, lidar=lidar, origin=origin)
        return np.asarray(pts, dtype=np.float64)[lidar == 0][:, :3] - shift

    def boxes_of(n):
        a = ds.infos[n]['annos']            # TOP stands 1.43 m ahead of the vehicle origin on every Waymo car
        return a['gt_boxes_lidar'], a['name'], (1.43, 0.0, 2.184)
    i, ctx['picked'][sensor] = pick(len(ds.infos), boxes_of, cloud_of)
    assert top['n'] == i
    frame = ctx['frames'][sensor] = ds.infos[i]['frame_id']
    assert abs(top['origin'][0] - shift[0] - 1.43) < 0.05 and abs(top['origin'][1] - shift[1]) < 0.05, top['origin']
    for role in roles:
        dr, extra, keep = dss[role], {}, None
        assert dr.infos[i]['frame_id'] == frame and \
            np.array_equal(dr.infos[i]['annos']['gt_boxes_lidar'], ds.infos[i]['annos']['gt_boxes_lidar'])
        if role == 'random':
            np.random.seed(fx.SEED)
            assert cfgs[role].DATA_CONFIG.HIST_DIST_REFERENCE_CFG == roles['scanpattern'][0]
            ctx['calibration'][sensor], _ = fx.install_calibration(ctx, cfgs[role], dr)
            extra = dict(calibration=ctx['calibration'][sensor])
        if role == 'oracle':
            def keep(xyz):
                return fx.match_values(top['pts'], top['lidar'], xyz) == 0
        xyz = dump(ctx, sensor, role, dr, i, top['pts'], top['origin'], top['line'], extra, keep)
        assert (fx.match_values(top['pts'], top['lidar'], xyz) == 0).all(), '%s keeps TOP points only' % role
        car_points(ctx, sensor, role, xyz, shift)


def sensor_pandar64(ctx, pick=None):
    """Pandar64's three views of fig_example_clouds_dump.pair_ps2n on ctx['frames']['pandar64'] or the frame `pick` chooses."""
    from pcdet.datasets.pandaset.pandaset_rings import ORIGIN
    sensor, roles = 'pandar64', runs_of('pandar64')
    cfgs = {r: fx.load_cfg(roles[r][0]) for r in roles}
    for c in cfgs.values():
        fx.assert_plain(c.DATA_CONFIG, ('TRAIN_FACTOR_SWAP', 'POINT_CONE_CROP', 'EVAL_RING_THIN'))
        assert int(c.DATA_CONFIG.get('MAX_SWEEPS', 1) or 1) == 1 and c.DATA_CONFIG.get('LIDAR_DEVICE', 0) == 0
    assert fx.config_diff(cfgs['scanpattern'].DATA_CONFIG, cfgs['oracle'].DATA_CONFIG) == ['RING_PATTERN']
    dss = {r: fx.build(cfgs[r], cfgs[r].DATA_CONFIG, True, ctx['logger']) for r in roles}
    ds, blk = dss['oracle'], cfgs['oracle'].DATA_CONFIG
    keys = [fx.pandaset_key(x) for x in ds.pandaset_infos]
    if pick is not None:
        def boxes_of(n):
            boxes, names, _ = ds._get_annotations(ds.pandaset_infos[n], ds._get_pose(ds.pandaset_infos[n]))
            return boxes, names, tuple(fx.pandaset_to_normative(ORIGIN))
        i, ctx['picked'][sensor] = pick(len(keys), boxes_of, lambda n: ds._get_lidar_points(
            ds.pandaset_infos[n], ds._get_pose(ds.pandaset_infos[n])), keys)
        ctx['frames'][sensor] = ctx['frames']['pandargt'] = keys[i]
    i = keys.index(ctx['frames'][sensor])
    st, line, origin = fx.pandar64_stored(ds, i, cfgs['scanpattern'].DATA_CONFIG.RING_PATTERN.LABEL_CACHE)
    for role in roles:
        dr, extra = dss[role], {}
        assert fx.pandaset_key(dr.pandaset_infos[i]) == keys[i], 'PandaSet infos differ'
        if role == 'random':
            np.random.seed(fx.SEED)
            assert cfgs[role].DATA_CONFIG.HIST_DIST_REFERENCE_CFG == roles['scanpattern'][0]
            ctx['calibration'][sensor], _ = fx.install_calibration(ctx, cfgs[role], dr)
            extra = dict(calibration=ctx['calibration'][sensor])
        xyz = dump(ctx, sensor, role, dr, i, st, origin, line, extra)
        car_points(ctx, sensor, role, xyz, fx.shift_of(blk))


def sensor_nuscenes(ctx, pick):
    """The nuScenes target view (evaluation mode on the TRAIN split, one sweep) of W2N_nuscenes_reference.npz."""
    from pcdet.datasets import point_calibration as pcal
    cfg = fx.load_cfg(runs_of('nuscenes')['oracle'][0])
    tcfg, split = pcal.calibration_target_config(cfg.DATA_CONFIG_TAR)
    assert split == 'train' and int(tcfg.get('MAX_SWEEPS', 1)) == 1
    ds = fx.build(cfg, tcfg, False, ctx['logger'])
    i, ctx['picked']['nuscenes'] = pick(
        len(ds.infos), lambda n: (ds.infos[n]['gt_boxes'], ds.infos[n]['gt_names'], (0.0, 0.0, 0.0)),
        lambda n: ds.get_lidar_with_sweeps(n, max_sweeps=1), [Path(x['lidar_path']).name for x in ds.infos])
    ctx['frames']['nuscenes'] = Path(ds.infos[i]['lidar_path']).stem
    stored, line = fx.nus_keyframe_lines(ds, i)
    ctx['picked']['nuscenes']['token'] = ds.infos[i]['token']
    xyz = dump(ctx, 'nuscenes', 'oracle', ds, i, fx.shifted(stored, tcfg), fx.shift_of(tcfg), line)
    car_points(ctx, 'nuscenes', 'oracle', xyz, fx.shift_of(tcfg))


def previews(out):
    pdir = out / 'preview'
    pdir.mkdir(parents=True, exist_ok=True)
    made = {}
    for s in list(RUNS) + list(NEAR):
        title, _, runs = RUNS[base_of(s)]
        rows = [('%s_%s' % (s, r[0]), '%s: %s' % (r[0], ROLE_TEXT[r[0]])) for r in runs]
        if all((out / ('%s.npz' % f)).exists() for f, _ in rows):
            fx.render_depth(out, pdir / ('%s.png' % s), title, rows, zoom=30.0 if s in ('kitti', 'pandargt') else 35.0)
            made['%s.png' % s] = title
    rows = [('kitti_%s_full' % r[0], '%s, before the crop: %s' % (r[0], ROLE_TEXT[r[0]])) for r in RUNS['kitti'][2]]
    if all((out / ('%s.npz' % f)).exists() for f, _ in rows):
        fx.render_depth(out, pdir / 'kitti_full.png', 'KITTI, the full scan', rows, zoom=30.0)
        made['kitti_full.png'] = 'KITTI, the full scan before the crop'
    return made


def merge(old, new):
    """The manifest of an earlier run of this tool in the same directory, updated by this run's: a file, sensor or check
    named by both is the new one's."""
    out = dict(old)
    names = {f['file'] for f in new['files']}
    for k, v in new.items():
        if k == 'files':
            out[k] = [f for f in old.get(k, []) if f['file'] not in names] + v
        elif k == 'counts':
            out[k] = {s: dict(old.get(k, {}).get(s, {}), **v.get(s, {})) for s in dict(old.get(k, {}), **v)}
        elif isinstance(v, dict):
            out[k] = dict(old.get(k, {}) or {}, **v)
        else:
            out[k] = v
    return out


def write_readme(out, m):
    kind = 'extra frames with a car near the sensor' if m.get('picked') else 'same frames'
    L = ['# Example clouds of the scan-pattern swap, 27 December 2026', '',
         'Written by `ST3D/tools/analysis/fig_example_scan_pattern_dump.py` at ST3D `%s`. ANALYSIS only. It adds to the export '
         'of 6 December (`%s/README.md`): %s, same arrays, same axes and conventions. That export holds Waymo and Pandar64 '
         'already (`W2N_waymo_*`, `Ps2N_pandar64_*`).' % (m['commit'], LEGACY, kind), '',
         'Every file is one TRAIN frame as the named run\'s loader returns it in training mode: augmentation off, after the '
         'data processor (range mask, shuffle, the downsampling), loader frame (SHIFT_COOR applied), np.random seeded with %d '
         'before the sample. The loaders are HEAD\'s, not each run\'s own commit.' % m['seed'], '', '## Status', '']
    L += ['- %s: %s' % kv for kv in m['status'].items()]
    L += ['', '## Files', '', '| file | what | points | in the voxel grid | boxes | lines | config |', '|---|---|---|---|---|---|---|']
    L += ['| `%s` | %s, %s | %d | %d | %d | %s | `%s` |'
          % (f['file'], f['dataset'], f['what'], f['points'], f['points_in_grid'], f['gt_boxes'],
             m['counts'][f['file'].split('_')[0]][f['role']]['lines'] or 'none stored', f['config']) for f in m['files']]
    L += ['', '## Runs', '', '| sensor | role | job | seed | frozen at | W&B run |', '|---|---|---|---|---|---|']
    for s in [s for s in m['status'] if s != 'kittifull']:
        title, _, runs = RUNS[base_of(s)]
        for role, _, jobs, frozen in runs:
            fr = frozen.split(' / ')
            for n, (j, seed, w) in enumerate(jobs):
                L.append('| %s | %s | %d | %d | %s | [%s](https://wandb.ai/nagisa/st3d/runs/%s) |'
                         % (title, role, j, seed, fr[n] if len(fr) == len(jobs) else frozen, w, w))
    for s, p in m['picked'].items():
        L += ['', '**%s** frame `%s`: the first TRAIN frame (Waymo every 50th, Lyft every 25th) with a car %g-%g m from the '
              'sensor (box length %g-%g m) holding at least %d recorded points. Its car: %s. Points of that car kept: %s. Ranges and '
              'bearings are about the sensor in the loader\'s axes, z unshifted.'
              % ((s, m['frames'][s]) + NEAR[s][1:] + CAR_LENGTH + (NEAR_MIN_POINTS, p, {
                  r: c.get('points_in_picked_car') for r, c in m['counts'].get(s, {}).items()}))]
    L += ['', '## Notes', '',
          '- **KITTI** is cropped to the camera\'s view in the three files without `_full`, as the manuscript\'s KITTI runs are (item 133 F). The '
          'downsampling acts on the full scan and the crop follows. Forward is +x. Lines come from the stored point order '
          '(`kitti_rings.rings_from_order`, 64 rings on this frame), ranked by elevation.',
          '- **`kitti_*_full.npz`** are the same clouds before the crop (the camera crop switched off, nothing else changed; the '
          'downsampling draw is seeded by the frame id, so it is the same draw). **The runs of the manuscript train on the '
          'camera\'s view of these clouds**, the files without `_full`.',
          '- **PandaSet-GT** has no laser lines. `line` in `pandargt_scanpattern.npz` is the index of nuScenes-32\'s line the '
          'point was kept for (0 = -30.67 deg, step 1.33 deg). The other two files have no `line`.',
          '- **Lyft-64 and Lyft-40**: `line` is the recovered ring of the run\'s own ring cache, ranked by elevation. Forward is '
          '-x. The scan-pattern run draws its line and azimuth phases per sample, so the file is one such draw. KITTI and '
          'PandaSet-GT draw from the frame id, so their files hold the cut the runs trained on in every epoch.',
          '- **Waymo**: the TOP lidar only (what both runs downsample), forward +x. `line` is the TOP beam, 0 = lowest. The '
          'recorded view is the parent config\'s frame without its side lidars, as `W2N_waymo_top.npz`.',
          '- **Lyft and Waymo random downsampling** uses the range-histogram calibration measured at start-up as `train.py` does; the '
          'draw of the 1,000 frames differs from the runs\' own, so the rates agree with theirs up to sampling noise.',
          '- Random downsampling matches the points per range bin on average over frames on KITTI, Lyft and Waymo, and per '
          'frame on PandaSet-GT, so on one frame the two counts differ on the former (see the table).', '',
          '## Checks', '', '- Every point of every file is a point of the stored frame, matched at 1 mm.']
    L += ['- %s: %s' % kv for kv in m['checks'].items()]
    L += ['- calibration %s: %s' % kv for kv in m['calibration'].items()]
    L += ['', '## Previews', ''] + ['- `preview/%s`: %s' % kv for kv in (m.get('previews') or {}).items()]
    (out / 'README.md').write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=LEGACY + '/scan_pattern_20261227')
    ap.add_argument('--sensors', nargs='+', default=DEFAULT, choices=DEFAULT + ['kittifull'] + list(NEAR))
    ap.add_argument('--calib_frames', type=int, default=None, help='default: the block\'s HIST_DIST_FRAMES, as train.py')
    ap.add_argument('--previews_only', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.previews_only:
        print(previews(out))
        return 0
    os.chdir(fx.TOOLS)
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    head = subprocess.run(['git', '-C', str(fx.TOOLS.parent), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip()
    ctx = dict(out=out, logger=common_utils.create_logger(), files=[], counts={}, calibration={}, checks={},
               frames={}, picked={},
               calib_frames=a.calib_frames, class_names=['Car', 'Pedestrian', 'Cyclist'])
    status = {}
    for s in a.sensors:
        print('[dump] ======== %s' % s, flush=True)
        try:
            globals()['sensor_%s' % s](ctx)
            status[s] = 'ok'
        except Exception as e:
            traceback.print_exc()
            status[s] = 'FAILED: %s: %s' % (type(e).__name__, e)
        gc.collect()
    m = dict(commit=head, seed=fx.SEED, calib_frames=a.calib_frames, status=status, counts=ctx['counts'], checks=ctx['checks'],
             frames=ctx['frames'], picked=ctx['picked'], calibration=ctx['calibration'], files=ctx['files'], previews=previews(out))
    if (out / 'manifest.json').exists():
        m = merge(json.loads((out / 'manifest.json').read_text()), m)
    (out / 'manifest.json').write_text(json.dumps(m, indent=1, default=str))
    write_readme(out, m)
    print(json.dumps(dict(status=status, frames=ctx['frames'], picked=ctx['picked'], counts=ctx['counts'],
                          checks=ctx['checks']), indent=1, default=str), flush=True)
    return 0 if all(v == 'ok' for v in status.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
