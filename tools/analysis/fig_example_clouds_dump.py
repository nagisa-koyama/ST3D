"""Example clouds for the manuscript's thinning / accumulation figure (paper session's request, 2026-12-06, from its user's review
of V-B: "thinning は depth view, accumulation は BEV"), widened the same day to every pair of tab:main. ANALYSIS only: it reads
the loaders, never trains, and no training code imports it. Labels are read to pick frames with cars at 10-40 m (a figure, not a
method).

From ST3D/tools inside the container (CPU; the three range-histogram rows' calibrations take most of the time):
    python analysis/fig_example_clouds_dump.py --out /home/koyama/data/fig_examples
    python analysis/fig_example_clouds_dump.py --out ... --previews_only        # re-render the PNGs from the npz files

For each pair: the source frame before the method's point operation, the same frame after it (the named job's config), the
equal-density control where one exists, and one target frame as its loader produces it. Every cloud is the LOADER's output
for one frame (training mode for sources, evaluation mode on the TRAIN split for target views, augmentation OFF, the row's data
processor, seeded random steps), in the loader frame (SHIFT_COOR applied).

  pair    point operation                       clouds (npz)                                                 preview
  W2N     lattice thinning 27807                waymo_full / _top / _lattice / _equaldensity (31823), nuscenes_reference   depth
  Ps2N    lattice thinning 28034                pandar64_full / _lattice / _equaldensity (31539), nuscenes_reference       depth
  Pf2Ps   thinning in PandarGT's cone 29330     pandargt_full / _conethinned, pandar64_reference                           depth
  N2W     accumulation 27471                    nuscenes_single / _accum, waymo_reference (27704's target)                 BEV
  N2K     accumulation 27468                    nuscenes_single / _accum, kitti_reference                                  BEV
  Ps2Pf   accumulation N = 4, 29327             pandar64_single / _accum, pandargt_reference                               BEV
  L2N     none (AdaBN + per-domain BN)          lyft40, lyft64 (38277's source blocks), lyft40_lattice (30312, ANALYSIS),   depth
                                                nuscenes_reference

Per-point side arrays come from matching each loader point to the stored cloud at 1 mm; a loader point with no stored
counterpart is an error, so every thinned cloud is checked to be a subset of its stored frame and every accumulated cloud to
contain its single sweep. A pair that fails is recorded in manifest.json / README.md and the others still run.
"""
import argparse
import copy
import gc
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

# Each config is the one in the job's log `cfg_file` line; JOBS gives the job's `code frozen at` commit and its W&B run.
CFG = dict(
    waymo_full='cfgs/da-ieee-access/centerpoint-sourceonly-waymo.yaml',                                # 27807's parent
    w2n_lat='cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml',                         # 27807
    w2n_den='cfgs/da-ieee-access/centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml',     # 31823
    n2w_acc='cfgs/da-ieee-access/centerpoint-gblobs-accum-legaldepth-nuscenes2kitti.yaml',             # 27471 (N->W teacher)
    n2w_tar='cfgs/da-ieee-access/centerpoint-gblobs-accum-legaldepth-st3d-nuscenes2waymo.yaml',        # 27704 (N->W student)
    n2k_acc='cfgs/da-ieee-access/centerpoint-accum-legaldepth-nuscenes2kitti.yaml',                    # 27468 (N->K teacher)
    ps_full='cfgs/da-ieee-access/centerpoint-sourceonly-pandaset.yaml',                                # 28034's parent
    ps2n_lat='cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml',                     # 28034
    ps2n_den='cfgs/da-ieee-access/centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml',  # 31539
    pf2ps='cfgs/da-ieee-access-b1/centerpoint-conecorr-pandaset-flash2spin-115ep.yaml',                # 29330
    ps2pf='cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml',                   # 29327
    l2n='cfgs/da-ieee-access/centerpoint-st3d-dsbn-adabnteacher-labelfreecuts-lyft2nuscenes.yaml',     # 38277 / 38278
    l2n_lat='cfgs/da-ieee-access/centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml',                   # 30312 (ANALYSIS)
)
JOBS = [  # (job, role, config key, frozen commit, W&B run)
    ('27807', 'W->N lattice thinning (method row)', 'w2n_lat', 'b3c3eec', '87h61vfd'),
    ('31823', 'W->N equal-density control', 'w2n_den', '7d5e0c4', '06mp9qfk'),
    ('28034', 'P_s->N lattice thinning (method row)', 'ps2n_lat', '34db697', 'lf9c36yn'),
    ('31539', 'P_s->N equal-density control (Pandar64 L row, target nuScenes)', 'ps2n_den', '0f38b7d', 'li7j89q6'),
    ('29330', 'P_f->P_s thinning in PandarGT\'s cone (method row)', 'pf2ps', 'b2e2d9b', 'yo9528we'),
    ('27471', 'N->W accumulation teacher', 'n2w_acc', 'df345c0', 'jguwly5u'),
    ('27704', 'N->W student (its target view only)', 'n2w_tar', '0c046ab', '5hzcs4e4'),
    ('27468', 'N->K accumulation teacher (Boston 15 / Singapore 10)', 'n2k_acc', 'df345c0', 'o3l96a3p'),
    ('29327', 'P_s->P_f accumulation N = 4 (method row)', 'ps2pf', 'ea6d560', 'otxal8b8'),
    ('38277', 'L->N method row (AdaBN teacher + per-domain BN; its source blocks)', 'l2n', 'c6454cb', 'ri926mec'),
    ('30312', 'Lyft-40 lattice thinning to nuScenes: ANALYSIS, not the L->N method row', 'l2n_lat', 'c7c3e88', 'wvzuo8eu'),
]
NUS_BLOCK = 'NUSCENES_N008'          # Boston: the 15-sweep block of 27471 / 27468
PANDARGT_MODEL = '/home/koyama/data/pcseg/render_study/sensor_models.json'   # fitted PandarGT origin (item 73's tools)
PAIRS = ['N2W', 'N2K', 'W2N', 'Ps2N', 'Pf2Ps', 'Ps2Pf', 'L2N']   # run order: nuScenes token first, then Waymo, PandaSet, Lyft
SEED = 666

# ---------------------------------------------------------------------------------------------------- pure helpers


def point_keys(xyz, q=1e-3):
    """One int64 key per point: x, y, z quantised to q metres, 20 bits each (|coordinate| < 524 m at 1 mm)."""
    k = np.round(np.asarray(xyz, dtype=np.float64)[:, :3] / q).astype(np.int64) + (1 << 19)
    if len(k) and (k.min() < 0 or k.max() >= (1 << 20)):
        raise ValueError('coordinates outside +-%.0f m cannot be keyed at q=%g' % ((1 << 19) * q, q))
    return (k[:, 0] << 40) | (k[:, 1] << 20) | k[:, 2]


def match_values(ref_xyz, ref_vals, qry_xyz, q=1e-3):
    """For each query point, the value of the reference point at the same position (quantised to q). Where several
    reference points share a position, the smallest value. Raises if any query point is absent from the reference, so a
    successful call is also the check that the query cloud is a subset of the reference."""
    rk, qk = point_keys(ref_xyz, q), point_keys(qry_xyz, q)
    vals = np.asarray(ref_vals)
    order = np.lexsort((vals, rk))
    rks, rvs = rk[order], vals[order]
    pos = np.searchsorted(rks, qk, side='left')
    ok = (pos < len(rks)) & (rks[np.minimum(pos, max(len(rks) - 1, 0))] == qk) if len(rks) else np.zeros(len(qk), bool)
    if not ok.all():
        raise ValueError('%d of %d query points are not in the reference cloud' % (int((~ok).sum()), len(qk)))
    return rvs[pos]


def cars_at_range(boxes, names, car_names, rmin=10.0, rmax=40.0, npts=None, min_pts=20, cone_half_deg=None):
    """Number of boxes named in `car_names` centred rmin..rmax m from (0, 0) in x, y, holding >= `min_pts` stored points
    (not tested when `npts` is None), and, with `cone_half_deg`, within that many degrees of +x. Names and counts may be
    longer than the boxes (KITTI's DontCare entries come last); only the first len(boxes) are read."""
    b = np.asarray(boxes, dtype=np.float64)
    if b.size == 0:
        return 0
    b = b.reshape(len(b), -1)
    r = np.hypot(b[:, 0], b[:, 1])
    ok = np.isin(np.asarray(names)[:len(b)], list(car_names)) & (r >= rmin) & (r <= rmax)
    if npts is not None:
        ok &= np.asarray(npts)[:len(b)] >= min_pts
    if cone_half_deg is not None:
        ok &= np.abs(np.degrees(np.arctan2(b[:, 1], b[:, 0]))) <= cone_half_deg
    return int(ok.sum())


def first_frame_with_cars(boxes_list, names_list, npts_list, car_names, rmin=10.0, rmax=40.0, min_pts=20, min_cars=6,
                          stride=50):
    """Index of the first frame (in steps of `stride`) holding at least `min_cars` boxes named in `car_names` whose centre
    lies rmin..rmax metres from the sensor (x, y) and which hold at least `min_pts` stored points (no point test when
    `npts_list` is None); None if none does."""
    for i in range(0, len(boxes_list), stride):
        npts = None if npts_list is None else npts_list[i]
        if cars_at_range(boxes_list[i], names_list[i], car_names, rmin, rmax, npts, min_pts) >= min_cars:
            return i
    return None


def sensor_angles_deg(xyz, origin):
    """(azimuth, elevation) in degrees of each point about `origin`: azimuth from +x towards +y (left), elevation above
    the x-y plane through the origin."""
    v = np.asarray(xyz, dtype=np.float64)[:, :3] - np.asarray(origin, dtype=np.float64)[:3]
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))


def rank_lines_by_elevation(line, el_deg):
    """Relabel line ids so 0 is the line with the lowest median elevation, 1 the next, ...; ids < 0 become -1."""
    line = np.asarray(line).astype(np.int64)
    out = np.full(len(line), -1, dtype=np.int16)
    has = line >= 0
    ids = np.unique(line[has])
    if len(ids) == 0:
        return out
    el = np.asarray(el_deg, dtype=np.float64)
    med = np.array([np.median(el[line == i]) for i in ids])
    rank = np.empty(len(ids), dtype=np.int64)
    rank[np.argsort(med, kind='stable')] = np.arange(len(ids))
    out[has] = rank[np.searchsorted(ids, line[has])]
    return out


def box_corners_bev(boxes):
    """(M, 4, 2) x, y corners of boxes (x, y, z, dx, dy, dz, heading, ...), heading counter-clockwise from +x."""
    b = np.asarray(boxes, dtype=np.float64)
    if b.size == 0:
        return np.zeros((0, 4, 2))
    b = b.reshape(len(b), -1)
    local = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])[None] * b[:, None, 3:5]
    c, s = np.cos(b[:, 6])[:, None], np.sin(b[:, 6])[:, None]
    return np.stack([local[..., 0] * c - local[..., 1] * s + b[:, None, 0],
                     local[..., 0] * s + local[..., 1] * c + b[:, None, 1]], axis=-1)


def pandaset_to_normative(xyz_ps):
    """One point in PandaSet ego axes (x right, y forward, z up) -> the loader's normative axes (x forward, y left)."""
    v = np.asarray(xyz_ps, dtype=np.float64)
    return np.array([v[1], -v[0], v[2]])


def distinct_sweep_count(sweeps, anchor_lidar_path):
    """How many of `sweeps` are distinct real sweeps, by the loader's rule (nuscenes_dataset.distinct_real_sweeps): an
    entry with no transform, the anchor's own file, or a file already seen is padding. The infos pad a keyframe near its
    scene start with copies of the last real sweep, which DO carry a transform, so a transform test alone counts them."""
    seen, n = {anchor_lidar_path}, 0
    for sw in sweeps:
        if sw.get('transform_matrix', None) is None or sw['lidar_path'] in seen:
            continue
        seen.add(sw['lidar_path'])
        n += 1
    return n


def forward_yaw_deg(stem):
    """Direction of the vehicle's forward axis in the LOADER frame of the npz `stem`, in degrees from +x towards +y:
    nuScenes +y (LIDAR_TOP, measured: the travel direction of every moving anchor), Lyft -x (sensor yaw 176-179 deg,
    experiments_md 20261106_01), and +x for Waymo, KITTI and PandaSet (normative axes)."""
    toks = Path(str(stem)).name.lower().split('_')
    if any(t.startswith('nuscenes') for t in toks):
        return 90.0
    if any(t.startswith('lyft') for t in toks):
        return 180.0
    return 0.0


def to_display_frame(z, stem):
    """A copy of the npz dict `z` turned about the z axis so the vehicle's forward is +x (left +y): points, origin and
    boxes (centre and heading). For drawing only; the npz files stay in the loader frame."""
    yaw = forward_yaw_deg(stem)
    if yaw == 0.0:
        return z
    a = -np.radians(yaw)
    c, s = np.cos(a), np.sin(a)
    z = dict(z)

    def turn(xy):
        xy = np.asarray(xy, dtype=np.float64)
        return np.stack([xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c], axis=-1)
    p = np.array(z['points'], dtype=np.float32, copy=True)
    p[:, :2] = turn(p[:, :2])
    z['points'] = p
    o = np.array(z['origin'], dtype=np.float32, copy=True)
    if np.isfinite(o).all():
        o[:2] = turn(o[:2])
    z['origin'] = o
    b = np.array(z['gt_boxes'], dtype=np.float32, copy=True).reshape(len(z['gt_boxes']), -1)
    if len(b):
        b[:, :2] = turn(b[:, :2])
        b[:, 6] = (b[:, 6] + a + np.pi) % (2 * np.pi) - np.pi
    z['gt_boxes'] = b
    return z


def config_diff(a, b, ignore=('_BASE_CONFIG_',)):
    """Top-level keys whose values differ between two config blocks (missing on one side counts), minus `ignore`."""
    return sorted(k for k in set(a) | set(b) if k not in ignore and (k not in a or k not in b or a[k] != b[k]))

# ---------------------------------------------------------------------------------------------------- loaders


def load_cfg(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    c = EasyDict()
    cfg_from_yaml_file(path, c)
    return c


def build(cfg, block, training, logger):
    from pcdet.datasets import build_dataloader
    ds, _, _ = build_dataloader(dataset_cfg=block, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=logger, training=training, model_ontology=cfg.get('ONTOLOGY', None))
    return ds


def sample(ds, index):
    """The loader's output for one frame, augmentation off, with np.random seeded so the random steps are reproducible."""
    from pcdet.datasets.point_calibration import _augmentation_off
    np.random.seed(SEED)
    with _augmentation_off(ds):
        d = ds[index]
    if isinstance(d, tuple):
        d = d[0]
    return d


def shifted(points, block):
    """A copy of `points` with the block's SHIFT_COOR added to x, y, z as the loaders add it (float32 add)."""
    p = np.array(points, copy=True)
    if block.get('SHIFT_COOR', None):
        p[:, 0:3] += np.array(block.SHIFT_COOR, dtype=np.float32)
    return p


def shift_of(block):
    return np.asarray(block.get('SHIFT_COOR', None) or [0.0, 0.0, 0.0], dtype=np.float64)


def check_frame(d, expect):
    got = str(d['frame_id'])
    assert got == str(expect), 'the loader returned frame %s, not %s (a training-mode resample?)' % (got, expect)


def install_calibration(ctx, cfg, ds):
    """The row's range-histogram calibration, installed exactly as tools/train.py does (calibration_target_config ->
    calibration_reference -> link_point_calibration). Returns (summary, the target's eval-mode view on its TRAIN split)."""
    from pcdet.datasets import point_calibration as pcal
    blk = pcal.source_data_config(cfg)      # DATA_CONFIG, or the one DATA_CONFIGS entry (the Lyft-40 rows)
    assert blk.get('HIST_DIST_ON_THE_FLY', False), 'this row calibrates on the fly'
    tcfg, tsplit = pcal.calibration_target_config(cfg.DATA_CONFIG_TAR)
    tcal = build(cfg, tcfg, False, ctx['logger'])
    reference, pc_range = pcal.calibration_reference(blk, ds, tcal, logger=ctx['logger'])
    nf = ctx['calib_frames'] or blk.get('HIST_DIST_FRAMES', 1000)
    pcal.link_point_calibration(ds, reference, num_frames=nf, num_bins=blk.get('HIST_DIST_BINS', 50),
                                max_dist=blk.get('HIST_DIST_MAX_DIST', 75.0), logger=ctx['logger'],
                                fov_degree=blk.get('HIST_DIST_FOV_DEGREE', None),
                                fov_heading=blk.get('HIST_DIST_FOV_HEADING', 0.0),
                                skip_point_budget=blk.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
    rate = ds.data_processor.per_bin_sample_rate()
    s = dict(frames=int(nf), reference=blk.get('HIST_DIST_REFERENCE_CFG', None) or 'target view (%s split)' % tsplit,
             in_grid=pc_range is not None, cone_deg=blk.get('HIST_DIST_FOV_DEGREE', None),
             rate_min=float(rate.min()), rate_max=float(rate.max()), bins_below_1=int((rate < 1).sum()))
    print('[dump] calibration: %s' % s, flush=True)
    return s, tcal


def save(ctx, name, d, extra, meta, frame, origin):
    pts = np.asarray(d['points'], dtype=np.float32)[:, :3]
    boxes = d.get('gt_boxes', None)
    boxes = np.zeros((0, 8), np.float32) if boxes is None else np.asarray(boxes, dtype=np.float32)
    for k in ('line', 'lidar', 'time_lag', 'sweep'):
        if k in extra and len(extra[k]) != len(pts):
            raise ValueError('%s: per-point array %s has %d rows for %d points' % (name, k, len(extra[k]), len(pts)))
    arrays = dict(points=pts, gt_boxes=boxes, gt_names=np.asarray(d.get('gt_names', []), dtype=str),
                  class_names=np.asarray(ctx['class_names'], dtype=str), frame_id=np.asarray(str(frame)),
                  origin=np.asarray(origin, dtype=np.float32))
    arrays.update(extra)
    np.savez_compressed(ctx['out'] / ('%s.npz' % name), **arrays)
    meta = dict(meta, file='%s.npz' % name, points=int(len(pts)), gt_boxes=int(len(boxes)), frame_id=str(frame),
                origin=[round(float(o), 3) for o in origin], arrays=sorted(arrays))
    ctx['files'].append(meta)
    print('[dump] %-30s %8d points, %3d boxes, frame %s' % (name, len(pts), len(boxes), frame), flush=True)
    return pts


def nus_pick(ctx, ds, need_sweeps=0):
    """The shared nuScenes token if this view holds it, else the first keyframe by the car rule (with `need_sweeps` real
    sweeps behind it), which becomes the shared token."""
    toks = [i['token'] for i in ds.infos]
    if ctx.get('nus_token') in toks:
        return toks.index(ctx['nus_token'])
    real = [distinct_sweep_count(i['sweeps'][:need_sweeps], i['lidar_path']) == need_sweeps for i in ds.infos]
    j = first_frame_with_cars([i['gt_boxes'][:, :7] if r else np.zeros((0, 7)) for i, r in zip(ds.infos, real)],
                              [i['gt_names'] for i in ds.infos], [i['num_lidar_pts'] for i in ds.infos], {'car'})
    assert j is not None, 'no nuScenes keyframe with 6 cars at 10-40 m and %d real sweeps' % need_sweeps
    if 'nus_token' not in ctx:
        ctx['nus_token'] = ds.infos[j]['token']
        ctx['nus_rule'] = '%s, the first keyframe (every 50th infos entry) with >= 6 car boxes centred 10-40 m from the ' \
            'sensor holding >= 20 points and %d real sweeps behind it' % (
                'Boston (n008)' if ds.dataset_cfg.get('VEHICLE', None) == 'n008' else 'all vehicles', need_sweeps)
    return j


def nus_keyframe_lines(ds, index):
    """The keyframe as get_lidar_with_sweeps returns it (unshifted) and each point's stored ring, ranked by elevation."""
    info = ds.infos[index]
    raw = np.fromfile(str(ds.root_path / info['lidar_path']), dtype=np.float32).reshape(-1, 5)
    stored = ds.get_lidar_with_sweeps(index, max_sweeps=1)
    ring = match_values(raw[:, :3], raw[:, 4].astype(np.int64), stored[:, :3])   # exact float32 values, no arithmetic
    _, el = sensor_angles_deg(stored, (0.0, 0.0, 0.0))
    return stored, rank_lines_by_elevation(ring, el)


def dump_nus_reference(ctx, pair, cfg, cfg_key):
    """`pair`'s nuScenes target view (its DATA_CONFIG_TAR, evaluation mode, TRAIN split), with the line per point."""
    from pcdet.datasets import point_calibration as pcal
    tcfg, tsplit = pcal.calibration_target_config(cfg.DATA_CONFIG_TAR)
    key = json.dumps({k: v for k, v in tcfg.items() if k != '_BASE_CONFIG_'}, sort_keys=True, default=str)
    cache = ctx.setdefault('nus_views', {})
    if key not in cache:
        cache[key] = build(cfg, tcfg, False, ctx['logger'])
    ds = cache[key]
    j = nus_pick(ctx, ds)
    stored, line = nus_keyframe_lines(ds, j)
    d = sample(ds, j)
    check_frame(d, Path(ds.infos[j]['lidar_path']).stem)
    xyz = np.asarray(d['points'])[:, :3]
    save(ctx, '%s_nuscenes_reference' % pair, d,
         dict(line=match_values(shifted(stored, tcfg), line, xyz).astype(np.int16), token=np.asarray(ds.infos[j]['token'])),
         dict(dataset='nuScenes', split=tsplit, config='%s (DATA_CONFIG_TAR, evaluation mode, MAX_SWEEPS %s)'
              % (CFG[cfg_key], tcfg.get('MAX_SWEEPS', 1)), job='the %s target view' % pair),
         ds.infos[j]['token'], shift_of(tcfg))


def waymo_stored(ds, info, calib_path):
    """The stored frame as the loader reads it (NLZ filter, tanh intensity), shifted as the loader shifts it, with the TOP
    line (0 = lowest beam, -1 = side lidar) and lidar id per point, and the TOP origin in the loader frame."""
    import pickle
    from pcdet.datasets.waymo.waymo_rings import ring_labelled_points
    with open(calib_path, 'rb') as f:
        calib = pickle.load(f)[info['point_cloud']['lidar_sequence']]
    raw = ds._raw_frame(info)
    counts = np.asarray(info['num_points_of_each_lidar']).astype(np.int64)
    pts, line = ring_labelled_points(raw, counts, calib)
    lidar = np.repeat(np.arange(len(counts)), counts)[raw[:, 5] == -1]
    origin = np.asarray(calib['extrinsic'], dtype=np.float64)[:3, 3] + shift_of(ds.dataset_cfg)
    return shifted(pts, ds.dataset_cfg), line, lidar, origin


def assert_plain(block, keys):
    for k in keys:
        assert block.get(k, None) is None, '%s changes the cloud; this tool does not replay it' % k


def waymo_pick(infos):
    return first_frame_with_cars([i['annos']['gt_boxes_lidar'] for i in infos], [i['annos']['name'] for i in infos],
                                 [i['annos']['num_points_in_gt'] for i in infos], {'Vehicle'})

# ---------------------------------------------------------------------------------------------------- pairs


def pair_w2n(ctx):
    logger = ctx['logger']
    c_full, c_lat, c_den = load_cfg(CFG['waymo_full']), load_cfg(CFG['w2n_lat']), load_cfg(CFG['w2n_den'])
    for c in (c_full, c_lat, c_den):
        assert_plain(c.DATA_CONFIG, ('TRAIN_FACTOR_SWAP', 'LIT_TRANSLATED', 'TRAIN_TOP_THIN', 'BEAM_DISTILL', 'BEAM_DROP'))
        assert int(c.DATA_CONFIG.get('MAX_SWEEPS', 1)) == 1, 'one Waymo frame expected'
    diff = config_diff(c_lat.DATA_CONFIG, c_full.DATA_CONFIG)
    assert diff == ['RING_PATTERN'], '27807 should differ from its parent only in RING_PATTERN: %s' % diff
    calib_path = c_lat.DATA_CONFIG.RING_PATTERN.TOP_CALIB
    ds_full = build(c_full, c_full.DATA_CONFIG, True, logger)
    ds_lat = build(c_lat, c_lat.DATA_CONFIG, True, logger)
    ds_den = build(c_den, c_den.DATA_CONFIG, True, logger)
    for ds in (ds_lat, ds_den):
        assert [i['frame_id'] for i in ds.infos] == [i['frame_id'] for i in ds_full.infos], 'Waymo infos differ'
    ids = [i['frame_id'] for i in ds_full.infos]
    wi = ids.index(ctx['waymo_frame']) if ctx.get('waymo_frame') in ids else waymo_pick(ds_full.infos)
    assert wi is not None, 'no Waymo TRAIN frame with 6 vehicles at 10-40 m'
    winfo = ds_full.infos[wi]
    wframe = winfo['frame_id']
    for ds in (ds_lat, ds_den):   # the same frame, the same labels before any thinning processor
        assert ds.infos[wi]['frame_id'] == wframe
        assert np.array_equal(ds.infos[wi]['annos']['gt_boxes_lidar'], winfo['annos']['gt_boxes_lidar'])
    ctx['waymo_frame'] = wframe
    cal, tcal = install_calibration(ctx, c_den, ds_den)
    del tcal
    ctx['calibration']['31823'] = cal

    st_pts, st_line, st_lidar, origin = waymo_stored(ds_full, winfo, calib_path)
    common = dict(dataset='Waymo', split='train')
    d = sample(ds_full, wi)
    check_frame(d, wframe)
    xyz = np.asarray(d['points'])[:, :3]
    line, lidar = match_values(st_pts, st_line, xyz), match_values(st_pts, st_lidar, xyz)
    save(ctx, 'W2N_waymo_full', d, dict(line=line.astype(np.int16), lidar=lidar.astype(np.int8)),
         dict(common, config=CFG['waymo_full'], job='27807\'s parent (the source-only Waymo view, 5 lidars)'),
         wframe, origin)
    top = dict(d)
    keep = lidar == 0
    top['points'] = np.asarray(d['points'])[keep]
    save(ctx, 'W2N_waymo_top', top, dict(line=line[keep].astype(np.int16), lidar=lidar[keep].astype(np.int8)),
         dict(common, config=CFG['waymo_full'], job='W2N_waymo_full, TOP lidar only (what 27807 / 31823 thin); '
              'gt_boxes as W2N_waymo_full'), wframe, origin)
    counts = dict(top=int(keep.sum()))
    for name, ds, cfgk, job in (('lattice', ds_lat, 'w2n_lat', '27807 (lattice thinning, the method row)'),
                                ('equaldensity', ds_den, 'w2n_den', '31823 (random per range bin to the lattice row\'s '
                                 'in-grid density; calibration on %d frames as train.py)' % cal['frames'])):
        d = sample(ds, wi)
        check_frame(d, wframe)
        xyz = np.asarray(d['points'])[:, :3]
        ln, li = match_values(st_pts, st_line, xyz), match_values(st_pts, st_lidar, xyz)   # subset of the stored frame
        assert (li == 0).all(), '%s keeps TOP points only' % job
        save(ctx, 'W2N_waymo_%s' % name, d, dict(line=ln.astype(np.int16), lidar=li.astype(np.int8)),
             dict(common, config=CFG[cfgk], job=job), wframe, origin)
        counts[name] = int(len(xyz))
    ctx['counts']['W2N'] = counts
    del ds_full, ds_lat, ds_den
    gc.collect()
    dump_nus_reference(ctx, 'W2N', c_den, 'w2n_den')


def nus_accum_dump(ctx, pair, cfg_key, job, reuse=None):
    """`pair`'s nuScenes source: the Boston block as trained, and the same block at MAX_SWEEPS 1. With `reuse` (a pair
    whose identical block was already sampled), the same clouds are written under this pair's name."""
    if reuse is not None:
        for kind in ('single', 'accum'):
            src, dst = '%s_nuscenes_%s.npz' % (reuse, kind), '%s_nuscenes_%s.npz' % (pair, kind)
            with np.load(ctx['out'] / src) as z:
                np.savez_compressed(ctx['out'] / dst, **{k: z[k] for k in z.files})
            m = dict(next(f for f in ctx['files'] if f['file'] == src))
            m.update(file=dst, config=m['config'].replace(CFG[ctx['nus_src_key']], CFG[cfg_key]),
                     job='%s: its Boston block is identical to %s\'s, so these are the same samples' % (job, reuse))
            ctx['files'].append(m)
            print('[dump] %-30s copied from %s' % (dst, src), flush=True)
        return
    logger = ctx['logger']
    c = load_cfg(CFG[cfg_key])
    blk = c.DATA_CONFIGS[NUS_BLOCK]
    assert_plain(blk, ('LEVEL_COOR', 'TRACK_AGG', 'RERENDER', 'SWEEP_COUNT_MIX', 'MAX_SWEEPS_BY_VEHICLE',
                       'ACCUMULATION_DEPTH_BY_RANGE', 'SWEEP_SELECTION', 'TRAIN_FACTOR_SWAP', 'TRAIN_BEAM_UPSAMPLE'))
    one = copy.deepcopy(blk)
    one.MAX_SWEEPS = 1
    ds_acc, ds_one = build(c, blk, True, logger), build(c, one, True, logger)
    assert [i['token'] for i in ds_one.infos] == [i['token'] for i in ds_acc.infos]
    depth = int(blk.MAX_SWEEPS)
    j = nus_pick(ctx, ds_acc, need_sweeps=depth - 1)
    tok = ds_acc.infos[j]['token']
    fid = Path(ds_acc.infos[j]['lidar_path']).stem
    assert np.array_equal(ds_one.infos[j]['gt_boxes'], ds_acc.infos[j]['gt_boxes'])
    common = dict(dataset='nuScenes (Boston, %s)' % blk.get('VEHICLE', '?'), split='train')
    origin = shift_of(blk)

    stored, line = nus_keyframe_lines(ds_one, j)
    d_one = sample(ds_one, j)
    check_frame(d_one, fid)
    one_xyz = np.asarray(d_one['points'])[:, :3]
    save(ctx, '%s_nuscenes_single' % pair, d_one,
         dict(line=match_values(shifted(stored, blk), line, one_xyz).astype(np.int16),
              time_lag=np.zeros(len(one_xyz), np.float32), token=np.asarray(tok)),
         dict(common, config='%s (%s, MAX_SWEEPS 1)' % (CFG[cfg_key], NUS_BLOCK),
              job='%s\'s Boston source block with one sweep: the keyframe alone' % job), tok, origin)
    raw = shifted(ds_acc.get_lidar_with_sweeps(j, max_sweeps=depth), blk)
    d_acc = sample(ds_acc, j)
    check_frame(d_acc, fid)
    acc_xyz = np.asarray(d_acc['points'])[:, :3]
    lag = match_values(raw[:, :3], raw[:, -1], acc_xyz)                 # every accumulated point is a stored sweep point
    match_values(acc_xyz, np.zeros(len(acc_xyz)), one_xyz)            # the keyframe is inside the accumulated cloud
    save(ctx, '%s_nuscenes_accum' % pair, d_acc, dict(time_lag=lag.astype(np.float32), token=np.asarray(tok)),
         dict(common, config='%s (%s, MAX_SWEEPS %d)' % (CFG[cfg_key], NUS_BLOCK, depth),
              job='%s (Boston %d sweeps, Singapore %s; ego- and object-motion compensated)'
              % (job, depth, c.DATA_CONFIGS.get('NUSCENES_N015', {}).get('MAX_SWEEPS', '?'))), tok, origin)
    ctx['counts'][pair] = dict(single=int(len(one_xyz)), accum=int(len(acc_xyz)), keyframe_in_accum=int((lag == 0).sum()),
                               depth=depth)
    ctx.update(nus_src_key=cfg_key, nus_src_pair=pair, nus_src_block=blk)


def pair_n2w(ctx):
    nus_accum_dump(ctx, 'N2W', 'n2w_acc', '27471')
    from pcdet.datasets import point_calibration as pcal
    c = load_cfg(CFG['n2w_tar'])
    wcfg, wsplit = pcal.calibration_target_config(c.DATA_CONFIG_TAR)
    ds = build(c, wcfg, False, ctx['logger'])
    ids = [i['frame_id'] for i in ds.infos]
    if ctx.get('waymo_frame') in ids:
        wj, note = ids.index(ctx['waymo_frame']), 'same Waymo frame as W2N'
    else:
        wj, note = waymo_pick(ds.infos), 'first Waymo frame by the car rule'
        assert wj is not None, 'no Waymo TRAIN frame with 6 vehicles at 10-40 m'
        ctx.setdefault('waymo_frame', ids[wj])
    d = sample(ds, wj)
    check_frame(d, ids[wj])
    save(ctx, 'N2W_waymo_reference', d, {},
         dict(dataset='Waymo', split=wsplit, config=CFG['n2w_tar'] + ' (DATA_CONFIG_TAR, evaluation mode)',
              job='the N->W target view of 27704 (%s)' % note), ids[wj], (np.nan, np.nan, np.nan))


def pair_n2k(ctx):
    c = load_cfg(CFG['n2k_acc'])
    prev = ctx.get('nus_src_block')
    same = prev is not None and config_diff(c.DATA_CONFIGS[NUS_BLOCK], prev) == []
    nus_accum_dump(ctx, 'N2K', 'n2k_acc', '27468', reuse=ctx['nus_src_pair'] if same else None)
    if same:
        ctx['counts']['N2K'] = dict(ctx['counts'][ctx['nus_src_pair']], copied_from=ctx['nus_src_pair'])
    from pcdet.datasets import point_calibration as pcal
    kcfg, ksplit = pcal.calibration_target_config(c.DATA_CONFIG_TAR)
    ds = build(c, kcfg, False, ctx['logger'])
    inf = ds.kitti_infos
    kj = first_frame_with_cars([i['annos']['gt_boxes_lidar'] for i in inf], [i['annos']['name'] for i in inf],
                               [i['annos']['num_points_in_gt'] for i in inf], {'Car'}, min_cars=4)
    assert kj is not None, 'no KITTI TRAIN frame with 4 cars at 10-40 m'
    fid = inf[kj]['point_cloud']['lidar_idx']
    d = sample(ds, kj)
    check_frame(d, fid)
    save(ctx, 'N2K_kitti_reference', d, {},
         dict(dataset='KITTI', split=ksplit, config=CFG['n2k_acc'] + ' (DATA_CONFIG_TAR, evaluation mode, FOV_POINTS_ONLY '
              '%s)' % kcfg.get('FOV_POINTS_ONLY', None), job='the N->K target view of 27468'), fid, shift_of(kcfg))


def pandaset_key(info):
    return '%s/%02d' % (info['sequence'], int(info['frame_idx']))


def pandaset_pick(ctx, ds):
    """The shared PandaSet frame if this dataset holds it, else the first frame (every 25th, with 3 preceding frames for
    the N = 4 accumulation) with >= 6 Car at 10-40 m, >= 2 of them inside PandarGT's +-30 deg cone."""
    from pcdet.datasets.motion_compensation import preceding_frames
    keys = [pandaset_key(i) for i in ds.pandaset_infos]
    if ctx.get('pandaset_frame') in keys:
        return keys.index(ctx['pandaset_frame'])
    for i in range(0, len(keys), 25):
        info = ds.pandaset_infos[i]
        if len(preceding_frames(ds._frame_index, info['sequence'], info['frame_idx'], 4)) < 3:
            continue
        boxes, names, _ = ds._get_annotations(info, ds._get_pose(info))
        if cars_at_range(boxes, names, {'Car'}) >= 6 and cars_at_range(boxes, names, {'Car'}, cone_half_deg=30.0) >= 2:
            ctx.setdefault('pandaset_frame', keys[i])
            return i
    raise AssertionError('no PandaSet TRAIN frame with 6 cars at 10-40 m, 2 of them in the cone')


def pandaset_sample(ds, i):
    d = sample(ds, i)
    info = ds.pandaset_infos[i]
    assert int(d['frame_id']) == int(info['frame_idx']) and \
        str(d.get('sequence', info['sequence'])).lstrip('0') == str(info['sequence']).lstrip('0'), \
        'the loader returned another frame (a training-mode resample?)'
    return d


def pandar64_stored(ds, i, label_cache):
    """Device-0 stored points of one frame as the loader computes them (no thinning), shifted, the channel label per point
    (pandaset_rings cache) ranked by elevation, and the Pandar64 origin in the loader frame."""
    from pcdet.datasets.pandaset.pandaset_rings import ORIGIN, load_cached_labels
    assert ds.ring_pattern_cfg is None and ds.ring_fov_cut_cfg is None and ds.dataset_cfg.get('LIDAR_DEVICE', 0) == 0
    assert ds.dataset_cfg.get('TRAIN_FACTOR_SWAP', None) is None
    info = ds.pandaset_infos[i]
    pts = ds._get_lidar_points(info, ds._get_pose(info))
    labels = load_cached_labels(label_cache, info['sequence'], info['frame_idx'], len(pts))
    origin = pandaset_to_normative(ORIGIN) + shift_of(ds.dataset_cfg)
    st = shifted(pts, ds.dataset_cfg)
    _, el = sensor_angles_deg(st, origin)
    return st, rank_lines_by_elevation(labels, el), origin


def pandargt_origin(block):
    with open(PANDARGT_MODEL) as f:
        o = json.load(f)['pandargt']['origin']
    return np.asarray(o, dtype=np.float64) + shift_of(block)


def pandar64_label_cache():
    return load_cfg(CFG['ps2n_lat']).DATA_CONFIG.RING_PATTERN.LABEL_CACHE


def pair_ps2n(ctx):
    logger = ctx['logger']
    c_full, c_lat, c_den = load_cfg(CFG['ps_full']), load_cfg(CFG['ps2n_lat']), load_cfg(CFG['ps2n_den'])
    for c in (c_full, c_lat, c_den):
        assert_plain(c.DATA_CONFIG, ('TRAIN_FACTOR_SWAP', 'POINT_CONE_CROP', 'EVAL_RING_THIN'))
        assert int(c.DATA_CONFIG.get('MAX_SWEEPS', 1) or 1) == 1 and c.DATA_CONFIG.get('LIDAR_DEVICE', 0) == 0
    diff = config_diff(c_lat.DATA_CONFIG, c_full.DATA_CONFIG)
    assert diff == ['RING_PATTERN'], '28034 should differ from its parent only in RING_PATTERN: %s' % diff
    ds_full = build(c_full, c_full.DATA_CONFIG, True, logger)
    ds_lat = build(c_lat, c_lat.DATA_CONFIG, True, logger)
    ds_den = build(c_den, c_den.DATA_CONFIG, True, logger)
    i = pandaset_pick(ctx, ds_full)
    key = pandaset_key(ds_full.pandaset_infos[i])
    for ds in (ds_lat, ds_den):
        assert pandaset_key(ds.pandaset_infos[i]) == key, 'PandaSet infos differ'
    cal, tcal = install_calibration(ctx, c_den, ds_den)
    del tcal
    ctx['calibration']['31539'] = cal
    st, line, origin = pandar64_stored(ds_full, i, c_lat.DATA_CONFIG.RING_PATTERN.LABEL_CACHE)
    counts = {}
    for name, ds, cfgk, job in (('full', ds_full, 'ps_full', '28034\'s parent (the source-only Pandar64 view)'),
                                ('lattice', ds_lat, 'ps2n_lat', '28034 (lattice thinning, the method row)'),
                                ('equaldensity', ds_den, 'ps2n_den', '31539 (channels inside the HDL-32E field of view, '
                                 'then random per range bin to the lattice row\'s in-grid density; calibration on %d '
                                 'frames as train.py)' % cal['frames'])):
        d = pandaset_sample(ds, i)
        xyz = np.asarray(d['points'])[:, :3]
        save(ctx, 'Ps2N_pandar64_%s' % name, d, dict(line=match_values(st, line, xyz).astype(np.int16)),
             dict(dataset='PandaSet (Pandar64)', split='train', config=CFG[cfgk], job=job), key, origin)
        counts[name] = int(len(xyz))
    ctx['counts']['Ps2N'] = counts
    del ds_full, ds_lat, ds_den
    gc.collect()
    dump_nus_reference(ctx, 'Ps2N', c_lat, 'ps2n_lat')


def pair_pf2ps(ctx):
    c = load_cfg(CFG['pf2ps'])
    blk = c.DATA_CONFIG
    assert_plain(blk, ('TRAIN_FACTOR_SWAP', 'POINT_CONE_CROP', 'RING_PATTERN', 'RING_FOV_CUT'))
    assert blk.get('LIDAR_DEVICE', 0) == 1 and int(blk.get('MAX_SWEEPS', 1) or 1) == 1
    ds = build(c, blk, True, ctx['logger'])
    i = pandaset_pick(ctx, ds)
    info = ds.pandaset_infos[i]
    key = pandaset_key(info)
    origin = pandargt_origin(blk)
    st = shifted(ds._get_lidar_points(info, ds._get_pose(info)), blk)
    # before: the same dataset with its histogram step not yet linked (sample_points_hist_based is then a no-op)
    assert ds.data_processor.hist_dist_src is None
    d = pandaset_sample(ds, i)
    before = np.asarray(d['points'])[:, :3]
    match_values(st, np.zeros(len(st)), before)
    common = dict(dataset='PandaSet (PandarGT)', split='train')
    save(ctx, 'Pf2Ps_pandargt_full', d, {}, dict(common, config=CFG['pf2ps'], job='29330 before its calibration is '
                                                 'linked (the histogram step is then a no-op): the unthinned PandarGT'),
         key, origin)
    cal, tcal = install_calibration(ctx, c, ds)
    ctx['calibration']['29330'] = cal
    d = pandaset_sample(ds, i)
    after = np.asarray(d['points'])[:, :3]
    match_values(before, np.zeros(len(before)), after)               # the thinned cloud is a subset of the unthinned one
    save(ctx, 'Pf2Ps_pandargt_conethinned', d, {},
         dict(common, config=CFG['pf2ps'], job='29330 (random per range bin to Pandar64\'s density inside the +-%g deg '
              'cone; calibration on %d frames as train.py)' % (cal['cone_deg'] / 2.0, cal['frames'])), key, origin)
    ctx['counts']['Pf2Ps'] = dict(full=int(len(before)), conethinned=int(len(after)))
    # the target view: the calibration's own target dataset (Pandar64, evaluation mode, TRAIN split), the same frame
    j = [pandaset_key(x) for x in tcal.pandaset_infos].index(key)
    st64, line64, origin64 = pandar64_stored(tcal, j, pandar64_label_cache())
    d = pandaset_sample(tcal, j)
    xyz = np.asarray(d['points'])[:, :3]
    save(ctx, 'Pf2Ps_pandar64_reference', d, dict(line=match_values(st64, line64, xyz).astype(np.int16)),
         dict(dataset='PandaSet (Pandar64)', split='train', config=CFG['pf2ps'] + ' (DATA_CONFIG_TAR, evaluation mode)',
              job='the P_f->P_s target view of 29330'), key, origin64)


def pair_ps2pf(ctx):
    from pcdet.datasets import point_calibration as pcal
    from pcdet.datasets.motion_compensation import preceding_frames
    c = load_cfg(CFG['ps2pf'])
    blk = c.DATA_CONFIG
    assert_plain(blk, ('TRAIN_FACTOR_SWAP', 'POINT_CONE_CROP', 'RING_PATTERN', 'RING_FOV_CUT'))
    assert blk.get('LIDAR_DEVICE', 0) == 0
    one = copy.deepcopy(blk)
    one.MAX_SWEEPS = 1
    ds_acc, ds_one = build(c, blk, True, ctx['logger']), build(c, one, True, ctx['logger'])
    i = pandaset_pick(ctx, ds_acc)
    info = ds_acc.pandaset_infos[i]
    key = pandaset_key(info)
    assert pandaset_key(ds_one.pandaset_infos[i]) == key
    st, line, origin = pandar64_stored(ds_one, i, pandar64_label_cache())
    common = dict(dataset='PandaSet (Pandar64)', split='train')
    d1 = pandaset_sample(ds_one, i)
    one_xyz = np.asarray(d1['points'])[:, :3]
    save(ctx, 'Ps2Pf_pandar64_single', d1, dict(line=match_values(st, line, one_xyz).astype(np.int16),
                                                sweep=np.zeros(len(one_xyz), np.int8)),
         dict(common, config=CFG['ps2pf'] + ' (MAX_SWEEPS 1)', job='29327\'s source with one frame'), key, origin)
    # the stored accumulated cloud, from the loader's own function; sweep k = k frames (0.1 s) before the anchor
    pose = ds_acc._get_pose(info)
    prev = preceding_frames(ds_acc._frame_index, info['sequence'], info['frame_idx'], int(blk.MAX_SWEEPS))
    lens = [len(ds_acc._get_lidar_points(info, pose))] + [len(ds_acc._get_lidar_points(ds_acc.pandaset_infos[k], pose))
                                                          for k in prev]
    acc_st = shifted(ds_acc._get_points_with_sweeps(info, pose), blk)
    assert len(acc_st) == sum(lens)
    sweep_st = np.repeat(np.arange(len(lens)), lens)
    d = pandaset_sample(ds_acc, i)
    acc_xyz = np.asarray(d['points'])[:, :3]
    sweep = match_values(acc_st, sweep_st, acc_xyz)                   # every accumulated point is a stored sweep point
    match_values(acc_xyz, np.zeros(len(acc_xyz)), one_xyz)            # the single frame is inside the accumulated cloud
    save(ctx, 'Ps2Pf_pandar64_accum', d, dict(sweep=sweep.astype(np.int8)),
         dict(common, config=CFG['ps2pf'], job='29327 (anchor + %d preceding frames, object-motion compensated)'
              % len(prev)), key, origin)
    ctx['counts']['Ps2Pf'] = dict(single=int(len(one_xyz)), accum=int(len(acc_xyz)), frames=len(lens),
                                  anchor_in_accum=int((sweep == 0).sum()))
    del ds_acc, ds_one
    gc.collect()
    tcfg, tsplit = pcal.calibration_target_config(c.DATA_CONFIG_TAR)
    ds_t = build(c, tcfg, False, ctx['logger'])
    j = [pandaset_key(x) for x in ds_t.pandaset_infos].index(key)
    d = pandaset_sample(ds_t, j)
    save(ctx, 'Ps2Pf_pandargt_reference', d, {},
         dict(dataset='PandaSet (PandarGT)', split=tsplit, config=CFG['ps2pf'] + ' (DATA_CONFIG_TAR, evaluation mode)',
              job='the P_s->P_f target view of 29327'), key, pandargt_origin(tcfg))


def pair_l2n(ctx):
    from pcdet.datasets.lyft import lyft_ring_pattern
    logger = ctx['logger']
    c, c_lat = load_cfg(CFG['l2n']), load_cfg(CFG['l2n_lat'])
    b40, b64, blat = c.DATA_CONFIGS.LYFT_40BEAM, c.DATA_CONFIGS.LYFT_64BEAM, c_lat.DATA_CONFIGS.LYFT_40BEAM
    for b in (b40, b64, blat):
        assert_plain(b, ('TRAIN_FACTOR_SWAP', 'LEVEL_COOR'))
        assert int(b.get('MAX_SWEEPS', 1)) == 1
    assert np.allclose(shift_of(blat), shift_of(b40)), 'the lattice row shifts Lyft-40 as the method row does'
    ds_lat = build(c_lat, blat, True, logger)
    ds_40, ds_64 = build(c, b40, True, logger), build(c, b64, True, logger)

    def stem(info):
        return Path(info['lidar_path']).stem
    li = first_frame_with_cars([i['gt_boxes'] for i in ds_lat.infos], [i['gt_names'] for i in ds_lat.infos], None,
                               {'car'}, stride=25)
    assert li is not None, 'no kept Lyft-40 TRAIN frame with 6 cars at 10-40 m'
    s40 = stem(ds_lat.infos[li])
    i40 = [stem(x) for x in ds_40.infos].index(s40)
    assert np.array_equal(ds_40.infos[i40]['gt_boxes'], ds_lat.infos[li]['gt_boxes'])
    i64 = first_frame_with_cars([i['gt_boxes'] for i in ds_64.infos], [i['gt_names'] for i in ds_64.infos], None,
                                {'car'}, stride=25)
    assert i64 is not None, 'no Lyft-64 TRAIN frame with 6 cars at 10-40 m'
    s64 = stem(ds_64.infos[i64])
    ctx['lyft_frames'] = dict(lyft40=s40, lyft64=s64)

    raw = ds_40.get_lidar_with_sweeps(i40, max_sweeps=1)
    entry = ds_lat._ring_cache[s40]
    lyft_ring_pattern.check_entry(s40, entry, raw, int(blat.RING_PATTERN.N_RINGS))
    o40 = shift_of(b40)
    st = shifted(raw, b40)
    _, el = sensor_angles_deg(st, o40)
    line = rank_lines_by_elevation(lyft_ring_pattern.ring_ids(entry['counts']), el)
    counts = {}
    for name, ds, idx, cfgk, job in (
            ('lyft40', ds_40, i40, 'l2n', '38277 / 38278: the L->N method row\'s Lyft-40 source block (the method changes '
             'no points)'),
            ('lyft40_lattice', ds_lat, li, 'l2n_lat', '30312: Lyft-40 thinned to the nuScenes lattice. ANALYSIS, not the '
             'L->N method row')):
        d = sample(ds, idx)
        check_frame(d, s40)
        xyz = np.asarray(d['points'])[:, :3]
        save(ctx, 'L2N_%s' % name, d, dict(line=match_values(st, line, xyz).astype(np.int16)),
             dict(dataset='Lyft (40-beam platform)', split='train', config=CFG[cfgk] + ' (LYFT_40BEAM)', job=job),
             s40, o40)
        counts[name] = int(len(xyz))
    d = sample(ds_64, i64)
    check_frame(d, s64)
    save(ctx, 'L2N_lyft64', d, {}, dict(dataset='Lyft (64-beam platform)', split='train', config=CFG['l2n'] +
                                        ' (LYFT_64BEAM)', job='38277 / 38278: the L->N method row\'s Lyft-64 source '
                                        'block (no ring index stored; another platform, so another frame)'),
         s64, shift_of(b64))
    counts['lyft64'] = int(len(d['points']))
    ctx['counts']['L2N'] = counts
    del ds_lat, ds_40, ds_64
    gc.collect()
    dump_nus_reference(ctx, 'L2N', c, 'l2n')

# ---------------------------------------------------------------------------------------------------- previews


INK, INK2, BLUE, ORANGE = '#191919', '#666666', '#257de0', '#f47230'
PREVIEWS = [   # (png, kind, title, rows of (npz stem, label))
    ('W2N', 'depth', r'W$\to$N: lattice thinning (27807) and its equal-density control (31823)',
     [('W2N_waymo_top', 'Waymo TOP, before thinning'), ('W2N_waymo_lattice', 'lattice thinning, 27807'),
      ('W2N_waymo_equaldensity', 'equal density, random, 31823'), ('W2N_nuscenes_reference', 'target: nuScenes')]),
    ('Ps2N', 'depth', r'P$_s\to$N: lattice thinning (28034) and its equal-density control (31539)',
     [('Ps2N_pandar64_full', "PandaSet's Pandar64, before thinning"), ('Ps2N_pandar64_lattice', 'lattice thinning, 28034'),
      ('Ps2N_pandar64_equaldensity', 'equal density, 31539'), ('Ps2N_nuscenes_reference', 'target: nuScenes')]),
    ('Pf2Ps', 'depth', r"P$_f\to$P$_s$: thinning in PandarGT's cone (29330)",
     [('Pf2Ps_pandargt_full', 'PandarGT, before thinning'), ('Pf2Ps_pandargt_conethinned', 'thinned in the cone, 29330'),
      ('Pf2Ps_pandar64_reference', 'target: Pandar64')]),
    ('L2N', 'depth', r'L$\to$N: no point operation (AdaBN + per-domain BN, 38277); the lattice row 30312 is ANALYSIS',
     [('L2N_lyft40', 'Lyft-40, as the source loader gives it'), ('L2N_lyft40_lattice', 'Lyft-40 lattice, 30312 (ANALYSIS)'),
      ('L2N_lyft64', 'Lyft-64 (another frame)'), ('L2N_nuscenes_reference', 'target: nuScenes')]),
    ('N2W', 'bev', r'N$\to$W: accumulation (27471, Boston 15 sweeps)',
     [('N2W_nuscenes_single', 'nuScenes keyframe'), ('N2W_nuscenes_accum', 'accumulated, 27471'),
      ('N2W_waymo_reference', 'target: Waymo')]),
    ('N2K', 'bev', r'N$\to$K: accumulation (27468, Boston 15 sweeps)',
     [('N2K_nuscenes_single', 'nuScenes keyframe'), ('N2K_nuscenes_accum', 'accumulated, 27468'),
      ('N2K_kitti_reference', 'target: KITTI')]),
    ('Ps2Pf', 'bev', r'P$_s\to$P$_f$: accumulation, N = 4 (29327)',
     [('Ps2Pf_pandar64_single', 'Pandar64, one frame'), ('Ps2Pf_pandar64_accum', 'accumulated, 29327'),
      ('Ps2Pf_pandargt_reference', 'target: PandarGT')]),
]


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def line_colours(line):
    """RGBA per point: a light-to-dark blue ramp by elevation rank (0 = lowest line = lightest), grey where line < 0."""
    import matplotlib
    from matplotlib.colors import to_rgba
    line = np.asarray(line)
    top = max(int(line.max()), 1) if len(line) else 1
    rgba = matplotlib.colormaps['Blues'](0.45 + 0.55 * np.clip(line, 0, None) / top)
    rgba[line < 0] = to_rgba(INK2)
    return rgba


def _load_rows(out, rows):
    got = []
    for f, lab in rows:
        p = out / ('%s.npz' % f)
        if p.exists():
            with np.load(p) as z:
                got.append((to_display_frame({k: z[k] for k in z.files}, f), lab))
    return got


def render_depth(out, png, title, rows, zoom=35.0):
    plt = _plt()
    rows = [(z, lab) for z, lab in _load_rows(out, rows) if np.isfinite(z['origin']).all()]
    if not rows:
        return None
    ang = [sensor_angles_deg(z['points'], z['origin']) for z, _ in rows]
    els = np.concatenate([e for _, e in ang])
    lo, hi = np.floor(np.percentile(els, 0.05)) - 1, np.ceil(np.percentile(els, 99.95)) + 1
    fig, axes = plt.subplots(len(rows), 2, figsize=(18, 2.3 * len(rows) + 0.9), squeeze=False,
                             gridspec_kw=dict(width_ratios=[3.3, 1]))
    for r, ((z, lab), (az, el)) in enumerate(zip(rows, ang)):
        col = line_colours(z['line']) if 'line' in z and (z['line'] >= 0).any() else None
        for ax, lim, s in ((axes[r, 0], 180.0, 0.8), (axes[r, 1], zoom, 2.5)):
            sel = np.abs(az) <= lim
            ax.scatter(az[sel], el[sel], s=s, c=INK2 if col is None else col[sel], marker='.', linewidths=0,
                       rasterized=True)
            ax.set_xlim(lim, -lim)
            ax.set_ylim(lo, hi)
            ax.set_ylabel('elevation (deg)', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(color='#e6e6e6', linewidth=0.5)
            ax.set_axisbelow(True)
        axes[r, 0].set_title('%s | frame %s | %d points | sensor at (%.2f, %.2f, %.2f) m'
                             % ((lab, str(z['frame_id']), len(z['points'])) + tuple(z['origin'])), loc='left',
                             fontsize=9, color=INK)
        axes[r, 1].set_title('front, |azimuth| <= %d deg' % zoom, loc='left', fontsize=9, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel('azimuth (deg, + = left of the sensor)', fontsize=8)
    fig.suptitle(title + '\ndepth view about each sensor origin, azimuth 0 = the vehicle\'s forward; colour: line by '
                 'elevation (light = lowest, dark = highest), grey = no line index', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def render_bev(out, png, title, rows, lim=50.0):
    plt = _plt()
    from matplotlib.lines import Line2D
    rows = _load_rows(out, rows)
    if not rows:
        return None
    fig, axes = plt.subplots(1, len(rows), figsize=(6.0 * len(rows), 6.8), squeeze=False)
    for ax, (z, lab) in zip(axes[0], rows):
        p = z['points']
        lag = z.get('time_lag', z.get('sweep', None))
        sel = (np.abs(p[:, 0]) <= lim) & (np.abs(p[:, 1]) <= lim)
        handles = []
        if lag is not None and (lag > 0).any():
            old = sel & (lag > 0)
            ax.scatter(p[old, 0], p[old, 1], s=0.3, c=ORANGE, marker='.', linewidths=0, rasterized=True)
            handles.append(Line2D([], [], color=ORANGE, marker='o', linestyle='', markersize=5,
                                  label='earlier sweeps (%d points)' % int((lag > 0).sum())))
        key = sel & (lag == 0) if lag is not None else sel
        ax.scatter(p[key, 0], p[key, 1], s=0.3, c=BLUE, marker='.', linewidths=0, rasterized=True)
        if handles:
            handles.append(Line2D([], [], color=BLUE, marker='o', linestyle='', markersize=5,
                                  label='keyframe / anchor (%d points)' % int((lag == 0).sum())))
        for cnr in box_corners_bev(z['gt_boxes']):
            ax.plot(np.r_[cnr[:, 0], cnr[0, 0]], np.r_[cnr[:, 1], cnr[0, 1]], color=INK, linewidth=0.7)
        if np.isfinite(z['origin']).all():
            ax.plot(z['origin'][0], z['origin'][1], marker='+', color=INK, markersize=8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_xlabel('x (m, forward)', fontsize=8)
        ax.set_ylabel('y (m, left)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(color='#e6e6e6', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title('%s | %d points | %d boxes\nframe %s' % (lab, len(p), len(z['gt_boxes']), str(z['frame_id'])),
                     loc='left', fontsize=8, color=INK)
        if handles:
            ax.legend(handles=handles, loc='upper right', fontsize=7, frameon=True)
    fig.suptitle(title + '\nBEV, +-%d m, each cloud turned so the vehicle\'s forward is +x; boxes: the loader\'s gt_boxes'
                 % lim, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def render_previews(out):
    pdir = out / 'preview'
    pdir.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, kind, title, rows in PREVIEWS:
        try:
            png = (render_depth if kind == 'depth' else render_bev)(out, pdir / ('%s.png' % name), title, rows)
            made[name] = 'preview/%s.png' % name if png else 'no npz to draw'
        except Exception as e:   # a preview must not cost the dumps
            traceback.print_exc()
            made[name] = 'FAILED: %s: %s' % (type(e).__name__, e)
        print('[preview] %s: %s' % (name, made[name]), flush=True)
    return made

# ---------------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='/home/koyama/data/fig_examples')
    ap.add_argument('--pairs', nargs='+', default=PAIRS, choices=PAIRS)
    ap.add_argument('--calib_frames', type=int, default=None, help='default: the block\'s HIST_DIST_FRAMES, as train.py')
    ap.add_argument('--previews_only', action='store_true', help='re-render preview/*.png from the npz files in --out')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.previews_only:
        made = render_previews(out)
        mf = out / 'manifest.json'
        if mf.exists():
            m = json.loads(mf.read_text())
            m['previews'] = made
            mf.write_text(json.dumps(m, indent=1, default=str))
            write_readme(out, m)
        return 0
    os.chdir(TOOLS)
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    git = ['git', '-C', str(TOOLS.parent)]
    head = subprocess.run(git + ['rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ['status', '--porcelain', '--untracked-files=no'], capture_output=True,
                           text=True).stdout.strip()
    ctx = dict(out=out, logger=common_utils.create_logger(), files=[], counts={}, calibration={},
               calib_frames=a.calib_frames, class_names=['Car', 'Pedestrian', 'Cyclist'])
    status = {}
    for p in [p for p in PAIRS if p in a.pairs]:
        print('[dump] ======== %s' % p, flush=True)
        try:
            globals()['pair_%s' % p.lower()](ctx)
            status[p] = 'ok'
        except Exception as e:
            traceback.print_exc()
            status[p] = 'FAILED: %s: %s' % (type(e).__name__, e)
        gc.collect()
        print('[dump] %s: %s' % (p, status[p]), flush=True)
    ctx.pop('nus_views', None)
    picks = dict(nuscenes_token=ctx.get('nus_token'), nuscenes_rule=ctx.get('nus_rule'), waymo_frame=ctx.get('waymo_frame'),
                 pandaset_frame=ctx.get('pandaset_frame'), lyft=ctx.get('lyft_frames'))
    m = dict(commit=head, tracked_changes_at_run=dirty or None, seed=SEED, calib_frames=a.calib_frames, status=status,
             picks=picks, counts=ctx['counts'], calibration=ctx['calibration'], files=ctx['files'],
             jobs=[dict(job=j, role=r, config=CFG[k], frozen=f, wandb='https://wandb.ai/nagisa/st3d/runs/%s' % w)
                   for j, r, k, f, w in JOBS])
    m['previews'] = render_previews(out)
    (out / 'manifest.json').write_text(json.dumps(m, indent=1, default=str))
    write_readme(out, m)
    print(json.dumps(dict(status=status, picks=picks, counts=ctx['counts'], previews=m['previews']), indent=1,
                     default=str), flush=True)
    return 0 if all(v == 'ok' for v in status.values()) else 1


def write_readme(out, m):
    pk = m['picks']
    L = ['# Example clouds for the thinning / accumulation figure, every pair of tab:main', '',
         'Written by `ST3D/tools/analysis/fig_example_clouds_dump.py` at ST3D `%s`%s. ANALYSIS only.'
         % (m['commit'], '' if not m.get('tracked_changes_at_run') else ' (tracked files modified at run time: %s)'
            % m['tracked_changes_at_run']), '',
         '**The loaders are HEAD\'s**, not each row\'s own commit (table below). Item 103\'s check (i) found HEAD\'s W->N data '
         'path equal to 27807\'s commit. For the other rows HEAD\'s loader was used, and nothing else was run to compare '
         'them.', '',
         'Every file is one frame as the row\'s loader returns it: training mode for source clouds, evaluation mode on the '
         'TRAIN split for target views (as train.py\'s calibration builds them), **augmentation off**, after the row\'s data '
         'processor (range mask, shuffle, the thinning step), in the LOADER frame (SHIFT_COOR applied). Random steps are '
         'seeded with np.random.seed(%d) before each sample. The range-histogram rows (31823, 31539, 29330) have their '
         'calibration installed exactly as train.py does%s.' % (m['seed'], '' if not m.get('calib_frames') else
                                                                 ', but on %d frames only' % m['calib_frames']), '',
         '## Status', '']
    L += ['- %s: %s' % (p, s) for p, s in m['status'].items()]
    L += ['', '## Frames (picked by label, for the figure; ANALYSIS)', '',
          '- Waymo TRAIN `%s`: the first frame (every 50th infos entry) with >= 6 Vehicle boxes centred 10-40 m from the '
          'sensor holding >= 20 stored points. The same frame for W2N and the N2W target view.' % pk.get('waymo_frame'),
          '- nuScenes TRAIN token `%s`: %s. The same token for the N2W / N2K sources and every nuScenes target view '
          '(W2N, Ps2N, L2N).' % (pk.get('nuscenes_token'), pk.get('nuscenes_rule')),
          '- PandaSet TRAIN `%s` (sequence / frame): the first frame (every 25th) with 3 preceding frames, >= 6 Car at '
          '10-40 m and >= 2 of them within 30 deg of forward. The same frame for Ps2N, Pf2Ps and Ps2Pf.'
          % pk.get('pandaset_frame'),
          '- Lyft TRAIN `%s`: the first frame (every 25th) of 30312\'s KEEP_FRAMES list with >= 6 cars at 10-40 m (Lyft infos '
          'carry no point counts); Lyft-64 likewise from 38277\'s 64-beam block.' % (pk.get('lyft'),),
          '- KITTI TRAIN: the first frame (every 50th) with >= 4 Car at 10-40 m holding >= 20 points.', '',
          '## Files', '', '| file | config | reproduces | dataset / split | frame | points | boxes |',
          '|---|---|---|---|---|---|---|']
    L += ['| `%s` | `%s` | %s | %s / %s | `%s` | %d | %d |' % (f['file'], f['config'], f['job'], f['dataset'], f['split'],
                                                              f['frame_id'], f['points'], f['gt_boxes'])
          for f in m['files']]
    L += ['', '## Rows', '', '| job | role | config | frozen at | W&B run |', '|---|---|---|---|---|']
    L += ['| %s | %s | `%s` | `%s` | [%s](%s) |' % (j['job'], j['role'], j['config'], j['frozen'],
                                                   j['wandb'].rsplit('/', 1)[-1], j['wandb']) for j in m['jobs']]
    L += ['', 'L->N: the method row (AdaBN teacher + per-domain BN) changes no points, so its two source blocks are dumped '
          'as the loader gives them. **30312 (Lyft-40 lattice thinning) is ANALYSIS, not the L->N method row.**', '',
          '## Arrays', '',
          '`points` (N, 3) float32 x, y, z (the loaders feed x, y, z only). `gt_boxes` float32 (x, y, z, dx, dy, dz, heading, '
          'then the 1-based class index into `class_names` that the training-mode loader appends); rows that recount drop '
          'boxes left without a point. **Read classes from `gt_boxes[:, 7]`, not `gt_names`**: after the data processor '
          'the two can be misaligned. `frame_id`. `origin` (3,): the sensor origin in the loader frame (NaN where not '
          'known: the five-lidar Waymo target view). Per point, where known: `line` (elevation rank of the laser line, '
          '0 = lowest; -1 = none, e.g. the Waymo side lidars), `lidar` (Waymo: 0 TOP, 1 FRONT, 2 SIDE_LEFT, 3 SIDE_RIGHT, '
          '4 REAR), `time_lag` (nuScenes, seconds before the keyframe), `sweep` (PandaSet, frames before the anchor at '
          '10 Hz).', '',
          '**Axes.** Every npz is in its LOADER frame, whose forward axis differs by dataset: +x for Waymo, KITTI and '
          'PandaSet (normative axes), **+y for nuScenes** (LIDAR_TOP, x to the right), **-x for Lyft** (sensor yaw '
          '176-179 deg). Rotate nuScenes by -90 deg and Lyft by 180 deg about z to put forward on +x; the previews do '
          'this (`to_display_frame`), the npz files are not rotated.', '',
          'Origins: Waymo the TOP extrinsic; nuScenes, KITTI and Lyft the lidar frame plus SHIFT_COOR; Pandar64 '
          '`pandaset_rings.ORIGIN` (the origin its ring labels and RING_PATTERN use); PandarGT the fitted origin in `%s`; '
          'both PandaSet origins plus SHIFT_COOR. Lines: Waymo from the TOP beam inclinations, nuScenes from the stored '
          'ring column, Pandar64 from the ring label cache, Lyft-40 from 30312\'s ring cache. PandarGT and Lyft-64 have '
          'none.' % PANDARGT_MODEL, '',
          '## Checks run in the job', '',
          '- 27807 and 28034 differ from their parent configs only in RING_PATTERN. Frame ids and stored boxes agree across '
          'the datasets of one pair before any thinning step. The loader returned the requested frame every time.',
          '- Every thinned point is a point of the stored frame, matched at 1 mm (lattice and equal-density rows; the '
          'cone-thinned PandarGT is a subset of the unthinned one). Every accumulated point is a stored sweep point, and '
          'the single sweep is inside the accumulated cloud (N2W, N2K, Ps2Pf).', '',
          '## Previews (`preview/`)', '']
    L += ['- %s: %s' % (k, v) for k, v in (m.get('previews') or {}).items()]
    L += ['', 'Thinning pairs: depth view (azimuth against elevation about each sensor origin; the full circle and the front '
          '+-35 deg), points coloured by line (light = lowest). Accumulation pairs: BEV +-50 m, keyframe blue, earlier '
          'sweeps orange, gt boxes black. The target view is the last panel of each.', '',
          'Reload: `d = np.load("W2N_waymo_lattice.npz"); xyz, line = d["points"], d["line"]`. Full metadata: '
          '`manifest.json`. Calibrations: `%s`.' % json.dumps(m.get('calibration', {}))]
    (out / 'README.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    sys.exit(main())
