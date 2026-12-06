"""Example clouds for the manuscript's thinning / accumulation figure (paper session's request, 2026-12-06, from its user's review
of V-B: "thinning は depth view, accumulation は BEV; W->N と N->W"). ANALYSIS only: it reads the loaders, never trains, and no
training code imports it. Labels are read to pick a frame with cars at 10-40 m (a figure, not a method).

From ST3D/tools inside the container (CPU, ~1 h, most of it the equal-density row's calibration):
    python analysis/fig_example_clouds_dump.py --out /home/koyama/data/fig_examples

Writes one npz per cloud plus README.md. Every cloud is the LOADER's output for one frame, as train.py's dataset returns it
(training mode, augmentation OFF, the row's data processor, shuffled), i.e. in the loader frame (SHIFT_COOR applied):
  W2N_waymo_full          27807's parent config (centerpoint-sourceonly-waymo): all five Waymo lidars
  W2N_waymo_top           the same cloud, TOP lidar only (what 27807 / 27850 / 31823 read before thinning)
  W2N_waymo_lattice       27807 (centerpoint-ringpattern-waymo2nuscenes): TOP thinned to nuScenes' 1.33 deg lattice
  W2N_waymo_equaldensity  31823 (centerpoint-global-toponly-recount-latcount-waymo2nuscenes): TOP thinned at random per range
                          bin to the lattice row's in-grid density, calibration installed as train.py does
  W2N_nuscenes_reference  the W->N target view (31823's DATA_CONFIG_TAR on nuScenes TRAIN, evaluation mode, one keyframe)
  N2W_nuscenes_single     27471's Boston block (NUSCENES_N008) at MAX_SWEEPS 1: the keyframe alone
  N2W_nuscenes_accum      27471's Boston block as trained: 15 sweeps, ego- and object-motion compensated
  N2W_waymo_reference     the N->W target view (27704's DATA_CONFIG_TAR on Waymo TRAIN, evaluation mode), same Waymo frame
Arrays: points (N, 3) float32 x, y, z; gt_boxes (M, 7+) float32 as the loader returns them (class index in the last column
when the loader adds it); gt_names; frame_id; plus per point where known: line (Waymo TOP line, 0 = lowest beam, -1 = side
lidar), lidar (0 TOP, 1 FRONT, 2 SIDE_LEFT, 3 SIDE_RIGHT, 4 REAR), time_lag (nuScenes seconds before the keyframe).
Per-point side arrays come from matching each loader point to the stored cloud at 1 mm; a loader point with no stored
counterpart is an error, so every thinned cloud is checked to be a subset of the stored frame, and the accumulated cloud to
contain the single keyframe.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

CFG_FULL = 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo.yaml'                          # 27807's parent
CFG_LAT = 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml'                 # 27807
CFG_DEN = 'cfgs/da-ieee-access/centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml'  # 31823
CFG_ACC = 'cfgs/da-ieee-access/centerpoint-gblobs-accum-legaldepth-nuscenes2kitti.yaml'      # 27471 (the N->W teacher)
CFG_N2W = 'cfgs/da-ieee-access/centerpoint-gblobs-accum-legaldepth-st3d-nuscenes2waymo.yaml'  # 27704 (N->W student)
ACC_BLOCK = 'NUSCENES_N008'
WAYMO_LIDARS = ['TOP', 'FRONT', 'SIDE_LEFT', 'SIDE_RIGHT', 'REAR']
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


def first_frame_with_cars(boxes_list, names_list, npts_list, car_names, rmin=10.0, rmax=40.0, min_pts=20, min_cars=6,
                          stride=50):
    """Index of the first frame (in steps of `stride`) holding at least `min_cars` boxes named in `car_names` whose centre
    lies rmin..rmax metres from the sensor (x, y) and which hold at least `min_pts` stored points; None if none does."""
    for i in range(0, len(boxes_list), stride):
        b = np.asarray(boxes_list[i], dtype=np.float64)
        if b.size == 0:
            continue
        b = b.reshape(len(b), -1)
        r = np.hypot(b[:, 0], b[:, 1])
        car = np.isin(np.asarray(names_list[i]), list(car_names))
        n = np.asarray(npts_list[i]) >= min_pts
        if int((car & n & (r >= rmin) & (r <= rmax)).sum()) >= min_cars:
            return i
    return None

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


def save(out, name, d, extra, meta, readme):
    pts = np.asarray(d['points'], dtype=np.float32)[:, :3]
    arrays = dict(points=pts, gt_boxes=np.asarray(d.get('gt_boxes', np.zeros((0, 7))), dtype=np.float32),
                  gt_names=np.asarray(d.get('gt_names', []), dtype=str), frame_id=np.asarray(str(d['frame_id'])))
    arrays.update(extra)
    np.savez_compressed(out / ('%s.npz' % name), **arrays)
    meta = dict(meta, file='%s.npz' % name, points=int(len(pts)), gt_boxes=int(len(arrays['gt_boxes'])),
                frame_id=str(d['frame_id']), arrays=sorted(arrays))
    readme.append(meta)
    print('[dump] %-24s %8d points, %3d boxes, frame %s' % (name, len(pts), len(arrays['gt_boxes']), d['frame_id']),
          flush=True)
    return pts


def waymo_stored(ds, info, calib_path):
    """The stored frame as the loader reads it (NLZ filter, tanh intensity), with TOP line and lidar id per point."""
    import pickle
    from pcdet.datasets.waymo.waymo_rings import ring_labelled_points
    with open(calib_path, 'rb') as f:
        calib = pickle.load(f)[info['point_cloud']['lidar_sequence']]
    raw = ds._raw_frame(info)
    counts = np.asarray(info['num_points_of_each_lidar']).astype(np.int64)
    pts, line = ring_labelled_points(raw, counts, calib)
    lidar = np.repeat(np.arange(len(counts)), counts)[raw[:, 5] == -1]
    shift = ds.dataset_cfg.get('SHIFT_COOR', None)
    if shift:
        pts[:, 0:3] += np.array(shift, dtype=np.float32)
    return pts, line, lidar


def assert_plain_waymo(block):
    for k in ('TRAIN_FACTOR_SWAP', 'LIT_TRANSLATED', 'TRAIN_TOP_THIN', 'BEAM_DISTILL', 'BEAM_DROP'):
        assert block.get(k, None) is None, '%s changes the cloud; this tool does not replay it' % k
    assert int(block.get('MAX_SWEEPS', 1)) == 1, 'one Waymo frame expected'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='/home/koyama/data/fig_examples')
    ap.add_argument('--calib_frames', type=int, default=None, help='default: the block\'s HIST_DIST_FRAMES, as train.py')
    a = ap.parse_args()
    os.chdir(TOOLS)
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    from pcdet.datasets import point_calibration as pcal
    logger = common_utils.create_logger()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(TOOLS.parent), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip()
    readme = []

    # ------------------------------------------------------------------ (a) W->N
    c_full, c_lat, c_den = load_cfg(CFG_FULL), load_cfg(CFG_LAT), load_cfg(CFG_DEN)
    for c in (c_full, c_lat, c_den):
        assert_plain_waymo(c.DATA_CONFIG)
    diff = sorted(set(c_lat.DATA_CONFIG) ^ set(c_full.DATA_CONFIG)) + sorted(
        k for k in set(c_lat.DATA_CONFIG) & set(c_full.DATA_CONFIG) if c_lat.DATA_CONFIG[k] != c_full.DATA_CONFIG[k])
    diff = [k for k in diff if k != '_BASE_CONFIG_']   # bookkeeping: which file a block came from, not a setting
    assert diff == ['RING_PATTERN'], '27807 should differ from its parent only in RING_PATTERN: %s' % diff
    calib_path = c_lat.DATA_CONFIG.RING_PATTERN.TOP_CALIB
    ds_full = build(c_full, c_full.DATA_CONFIG, True, logger)
    ds_lat = build(c_lat, c_lat.DATA_CONFIG, True, logger)
    ds_den = build(c_den, c_den.DATA_CONFIG, True, logger)
    for ds in (ds_lat, ds_den):
        assert [i['frame_id'] for i in ds.infos] == [i['frame_id'] for i in ds_full.infos], 'Waymo infos differ'

    infos = ds_full.infos
    wi = first_frame_with_cars([i['annos']['gt_boxes_lidar'] for i in infos], [i['annos']['name'] for i in infos],
                               [i['annos']['num_points_in_gt'] for i in infos], {'Vehicle'})
    assert wi is not None, 'no Waymo TRAIN frame with 6 vehicles at 10-40 m'
    winfo = infos[wi]
    wframe = winfo['frame_id']
    for ds in (ds_lat, ds_den):   # the same frame, the same labels before any thinning processor
        assert ds.infos[wi]['frame_id'] == wframe
        assert np.array_equal(ds.infos[wi]['annos']['gt_boxes_lidar'], winfo['annos']['gt_boxes_lidar'])

    # the equal-density row's calibration, installed exactly as train.py does (tools/train.py, calibration_reference)
    blk = c_den.DATA_CONFIG
    assert blk.get('HIST_DIST_ON_THE_FLY', False), '31823 calibrates on the fly'
    tcfg, tsplit = pcal.calibration_target_config(c_den.DATA_CONFIG_TAR)
    tcal = build(c_den, tcfg, False, logger)
    reference, pc_range = pcal.calibration_reference(blk, ds_den, tcal, logger=logger)
    nf = a.calib_frames or blk.get('HIST_DIST_FRAMES', 1000)
    pcal.link_point_calibration(ds_den, reference, num_frames=nf, num_bins=blk.get('HIST_DIST_BINS', 50),
                                max_dist=blk.get('HIST_DIST_MAX_DIST', 75.0), logger=logger,
                                fov_degree=blk.get('HIST_DIST_FOV_DEGREE', None),
                                fov_heading=blk.get('HIST_DIST_FOV_HEADING', 0.0),
                                skip_point_budget=blk.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
    rate = ds_den.data_processor.per_bin_sample_rate()
    print('[dump] equal-density calibration: %d frames, reference %s, in grid %s, rate %.3f..%.3f'
          % (nf, blk.get('HIST_DIST_REFERENCE_CFG'), pc_range is not None, rate.min(), rate.max()), flush=True)

    st_pts, st_line, st_lidar = waymo_stored(ds_full, winfo, calib_path)
    common = dict(dataset='Waymo', split='train', commit=head, augmentation='off', seed=SEED)
    d = sample(ds_full, wi)
    full_xyz = np.asarray(d['points'])[:, :3]
    line = match_values(st_pts, st_line, full_xyz)
    lidar = match_values(st_pts, st_lidar, full_xyz)
    save(out, 'W2N_waymo_full', d, dict(line=line.astype(np.int16), lidar=lidar.astype(np.int8)),
         dict(common, config=CFG_FULL, job='27807 without RING_PATTERN (its parent; the source-only Waymo view, 5 lidars)'),
         readme)
    top = dict(d)
    keep = lidar == 0
    top['points'] = np.asarray(d['points'])[keep]
    save(out, 'W2N_waymo_top', top, dict(line=line[keep].astype(np.int16), lidar=lidar[keep].astype(np.int8)),
         dict(common, config=CFG_FULL, job='W2N_waymo_full restricted to the TOP lidar (what the W->N rows thin); '
              'gt_boxes as W2N_waymo_full'), readme)
    top_n = int(keep.sum())

    d = sample(ds_lat, wi)
    lat_xyz = np.asarray(d['points'])[:, :3]
    l_line, l_lidar = match_values(st_pts, st_line, lat_xyz), match_values(st_pts, st_lidar, lat_xyz)
    assert (l_lidar == 0).all(), 'the lattice row keeps TOP points only'
    save(out, 'W2N_waymo_lattice', d, dict(line=l_line.astype(np.int16), lidar=l_lidar.astype(np.int8)),
         dict(common, config=CFG_LAT, job='27807 (lattice thinning, the W->N method row; gt_boxes recounted on the '
              'thinned cloud)'), readme)
    lat_n = len(lat_xyz)

    d = sample(ds_den, wi)
    den_xyz = np.asarray(d['points'])[:, :3]
    e_line, e_lidar = match_values(st_pts, st_line, den_xyz), match_values(st_pts, st_lidar, den_xyz)
    assert (e_lidar == 0).all(), 'the equal-density row keeps TOP points only (LIDAR_INDICES [0])'
    save(out, 'W2N_waymo_equaldensity', d, dict(line=e_line.astype(np.int16), lidar=e_lidar.astype(np.int8)),
         dict(common, config=CFG_DEN, job='31823 (random per-range thinning to the lattice row\'s in-grid density; '
              'calibration on %d frames as train.py)' % nf), readme)
    den_n = len(den_xyz)

    del ds_full, ds_lat, ds_den, reference, tcal, infos   # Waymo TRAIN infos are large; the nuScenes ones come next
    import gc
    gc.collect()

    # ------------------------------------------------------------------ (b) N->W, and the nuScenes reference of (a)
    c_acc = load_cfg(CFG_ACC)
    ablk = c_acc.DATA_CONFIGS[ACC_BLOCK]
    for k in ('LEVEL_COOR', 'TRACK_AGG', 'RERENDER', 'SWEEP_COUNT_MIX', 'MAX_SWEEPS_BY_VEHICLE'):
        assert ablk.get(k, None) is None, '%s changes the cloud; this tool does not replay it' % k
    one = copy.deepcopy(ablk)
    one.MAX_SWEEPS = 1
    ds_acc = build(c_acc, ablk, True, logger)
    ds_one = build(c_acc, one, True, logger)
    assert [i['token'] for i in ds_one.infos] == [i['token'] for i in ds_acc.infos]
    ninf = ds_acc.infos
    depth = int(ablk.MAX_SWEEPS)
    real = [all(s.get('transform_matrix', None) is not None for s in i['sweeps'][:depth - 1]) for i in ninf]
    nj = first_frame_with_cars([i['gt_boxes'][:, :7] if r else np.zeros((0, 7)) for i, r in zip(ninf, real)],
                               [i['gt_names'] for i in ninf], [i['num_lidar_pts'] for i in ninf], {'car'})
    assert nj is not None, 'no nuScenes Boston TRAIN keyframe with 6 cars at 10-40 m and %d real sweeps' % depth
    ntok = ninf[nj]['token']
    assert np.array_equal(ds_one.infos[nj]['gt_boxes'], ninf[nj]['gt_boxes'])
    ncommon = dict(dataset='nuScenes', split='train', commit=head, augmentation='off', seed=SEED)

    d_one = sample(ds_one, nj)
    one_xyz = np.asarray(d_one['points'])[:, :3]
    save(out, 'N2W_nuscenes_single', d_one, dict(time_lag=np.zeros(len(one_xyz), np.float32), token=np.asarray(ntok)),
         dict(ncommon, config=CFG_ACC + ' (%s, MAX_SWEEPS 1)' % ACC_BLOCK,
              job='27471\'s Boston source block with one sweep: the keyframe alone'), readme)
    raw = ds_acc.get_lidar_with_sweeps(nj, max_sweeps=depth)
    if ablk.get('SHIFT_COOR', None):
        raw[:, 0:3] += np.array(ablk.SHIFT_COOR, dtype=np.float32)
    d_acc = sample(ds_acc, nj)
    acc_xyz = np.asarray(d_acc['points'])[:, :3]
    lag = match_values(raw[:, :3], raw[:, -1], acc_xyz)
    k0 = lag == 0
    match_values(acc_xyz, np.zeros(len(acc_xyz)), one_xyz)            # the keyframe is inside the accumulated cloud
    save(out, 'N2W_nuscenes_accum', d_acc, dict(time_lag=lag.astype(np.float32), token=np.asarray(ntok)),
         dict(ncommon, config=CFG_ACC + ' (%s, MAX_SWEEPS %d)' % (ACC_BLOCK, depth),
              job='27471 (the N->W teacher\'s source: Boston 15 sweeps, Singapore 10; motion-compensated)'), readme)

    # (a)'s nuScenes reference: the W->N target view on TRAIN (what train.py measures; MAX_SWEEPS of that block)
    ds_nt = build(c_den, tcfg, False, logger)
    tj = [i['token'] for i in ds_nt.infos].index(ntok)
    d = sample(ds_nt, tj)
    save(out, 'W2N_nuscenes_reference', d, dict(token=np.asarray(ntok)),
         dict(ncommon, config=CFG_DEN + ' (DATA_CONFIG_TAR, %s split, evaluation mode, MAX_SWEEPS %s)'
              % (tsplit, tcfg.get('MAX_SWEEPS', 1)), job='the W->N target view (same keyframe as N2W_nuscenes_*)'),
         readme)

    # (b)'s Waymo reference: the N->W target view on TRAIN, the same Waymo frame as (a)
    c_n2w = load_cfg(CFG_N2W)
    wcfg, wsplit = pcal.calibration_target_config(c_n2w.DATA_CONFIG_TAR)
    ds_wt = build(c_n2w, wcfg, False, logger)
    ids = [i['frame_id'] for i in ds_wt.infos]
    note = 'same Waymo frame as W2N_*'
    if wframe in ids:
        wj = ids.index(wframe)
    else:
        wj = first_frame_with_cars([i['annos']['gt_boxes_lidar'] for i in ds_wt.infos],
                                   [i['annos']['name'] for i in ds_wt.infos],
                                   [i['annos']['num_points_in_gt'] for i in ds_wt.infos], {'Vehicle'})
        note = 'the W2N frame is not in this view\'s infos; first frame by the same rule'
    d = sample(ds_wt, wj)
    save(out, 'N2W_waymo_reference', d, {},
         dict(common, config=CFG_N2W + ' (DATA_CONFIG_TAR, %s split, evaluation mode)' % wsplit,
              job='the N->W target view of 27704 (%s)' % note), readme)

    summary = dict(waymo_frame=wframe, waymo_index=int(wi), nuscenes_token=ntok, nuscenes_index=int(nj),
                   top_points=top_n, lattice_points=lat_n, equaldensity_points=den_n,
                   lattice_over_top=lat_n / max(top_n, 1), equaldensity_over_lattice=den_n / max(lat_n, 1),
                   accum_points=int(len(acc_xyz)), keyframe_points=int(len(one_xyz)), keyframe_in_accum=int(k0.sum()),
                   commit=head, seed=SEED)
    (out / 'manifest.json').write_text(json.dumps(dict(summary=summary, files=readme), indent=1, default=str))
    write_readme(out, summary, readme)
    print('[dump] checks passed: lattice and equal-density clouds are subsets of the stored TOP frame; the keyframe is '
          'inside the accumulated cloud (%d of %d accumulated points have time lag 0, keyframe %d)'
          % (int(k0.sum()), len(acc_xyz), len(one_xyz)), flush=True)
    print(json.dumps(summary, indent=1, default=str))


def write_readme(out, s, files):
    L = ['# Example clouds for the thinning / accumulation figure', '',
         'Written by `ST3D/tools/analysis/fig_example_clouds_dump.py` at ST3D `%s`. ANALYSIS only.' % s['commit'], '',
         'Every file is one frame as the row\'s loader returns it in training mode (evaluation mode for the two target '
         'views), **augmentation off**, after the row\'s data processor (range mask, shuffle, the thinning step), in the '
         'LOADER frame (SHIFT_COOR applied; Waymo 0, nuScenes z + 1.75 m unless the block says otherwise). Random steps '
         'are seeded with np.random.seed(%d) before each sample.' % s['seed'], '',
         'Frames (picked by label, for the figure): the first Waymo TRAIN frame, in steps of 50 through the infos, with at '
         'least 6 Vehicle boxes centred 10-40 m from the sensor holding >= 20 stored points: **%s** (infos index %d). The '
         'first nuScenes Boston TRAIN keyframe, same rule for `car`, with %s real sweeps behind it: **%s** (index %d).'
         % (s['waymo_frame'], s['waymo_index'], 'all', s['nuscenes_token'], s['nuscenes_index']), '',
         '| file | config | reproduces | dataset / split | frame | points | boxes |', '|---|---|---|---|---|---|---|']
    for f in files:
        L.append('| `%s` | `%s` | %s | %s / %s | `%s` | %d | %d |' % (f['file'], f['config'], f['job'], f['dataset'],
                                                                        f['split'], f['frame_id'], f['points'],
                                                                        f['gt_boxes']))
    L += ['', 'Arrays in every file: `points` (N, 3) float32 x, y, z (the loaders feed x, y, z only); `gt_boxes` float32 '
          '(x, y, z, dx, dy, dz, heading, then the class index the loader appends; the thinned rows have recounted, so '
          'boxes left with no point are dropped); `gt_names`; `frame_id`. Waymo files also hold `line` (TOP beam index, 0 = '
          'lowest, -1 = side lidar) and `lidar` (0 TOP, 1 FRONT, 2 SIDE_LEFT, 3 SIDE_RIGHT, 4 REAR). nuScenes N2W files hold '
          '`time_lag` (seconds before the keyframe; 0 = the keyframe) and `token`.', '',
          'Counts: TOP %d points, lattice %d (%.3f of TOP), equal density %d (%.2f of lattice); accumulated %d points, of '
          'which %d at time lag 0 (the keyframe file alone: %d).' % (s['top_points'], s['lattice_points'],
                                                                      s['lattice_over_top'], s['equaldensity_points'],
                                                                      s['equaldensity_over_lattice'], s['accum_points'],
                                                                      s['keyframe_in_accum'], s['keyframe_points']), '',
          'Checks run in the job: 27807 differs from its parent config only in RING_PATTERN; every lattice and '
          'equal-density point is a point of the stored TOP frame (matched at 1 mm); the keyframe cloud is inside the '
          'accumulated one; frame ids and stored boxes agree across the datasets before any thinning step.', '',
          'Reload: `d = np.load("W2N_waymo_lattice.npz"); xyz = d["points"]; line = d["line"]`.', '',
          'Full metadata: `manifest.json`.']
    (out / 'README.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
