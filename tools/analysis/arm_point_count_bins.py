"""Points and occupied voxels per 5-m range bin, as the detector sees them, in a scan-pattern (lattice) arm, its
density-matched twin and the target (experiments_md 20261003_05 §5 item 28; paper review round 3, B-2). CPU, analysis.

Per config: the SOURCE train split in training mode, as trained (augmentation on; a config with HIST_DIST_ON_THE_FLY
gets its density calibration installed as train.py does, over HIST_DIST_FRAMES frames, the target measured on its
TRAIN split), and the TARGET train split in eval mode (calibration_target_config, the view the calibration measures).
Counted after the full __getitem__, so after the range cut, the thinning, the recount and the voxelisation, per frame in
5-m bins of horizontal range from the (shifted) origin, 0-75 m:
- `points`: points inside the full POINT_CLOUD_RANGE, z included: the points the voxel generator takes. The processor's
  range mask (`mask_points_by_range`) cuts x and y only, so `d['points']` still holds points above and below the voxel
  grid; on nuScenes beyond 50 m about two thirds of them (upward beams on buildings and trees);
- `points_all`: every point of `d['points']` (x, y cut only), the count 20261005_01 §15.6 reported;
- `voxels`: occupied voxels.
No label is read beyond what the training loader itself reads.

    python analysis/arm_point_count_bins.py measure <cfg> <frames> <out.json> [<DATA_CONFIGS entry>]
(the entry, e.g. LYFT_64BEAM, picks one platform of a multi-source config: experiments_md T05 item 127)
    python analysis/arm_point_count_bins.py report <lattice.json> <density.json> [<label>]
    python analysis/arm_point_count_bins.py gate <lattice.json> <density.json>   # exit 1 unless `points` reads MATCHED
(the gate is the `afterok` step before item 133 F's GPU rows; experiments_md T05 item 133)
"""
import json
import sys

import numpy as np

EDGES = np.arange(0.0, 80.0, 5.0)     # 0, 5, ..., 75 m: 15 bins
DECISION_MAX = 70.0                   # the pre-declared reading covers 0-70 m (14 bins)
FRAME_BAND = (0.9, 1.1)               # lattice / density points per frame, 0-70 m
BIN_BAND = (0.8, 1.25)                # per bin, for bins holding >= 1% of the target's 0-70 m points
MIN_BIN_SHARE = 0.01


def bin_counts(xy):
    """Count per 5-m bin of horizontal range; points at or beyond 75 m are not counted."""
    r = np.hypot(xy[:, 0], xy[:, 1])
    return np.histogram(r[r < EDGES[-1]], bins=EDGES)[0]


def in_voxel_range(points, pc_range):
    """Points the voxel generator takes: inside [min, max) of POINT_CLOUD_RANGE on x, y AND z."""
    lo, hi = np.asarray(pc_range[:3]), np.asarray(pc_range[3:6])
    return points[np.all((points[:, :3] >= lo) & (points[:, :3] < hi), axis=1)]


def voxel_xy(coords, voxel_size, pc_range):
    """Voxel centres (x, y) from the voxel generator's (z, y, x) indices of ONE frame (no batch column)."""
    return np.stack([(coords[:, 2] + 0.5) * voxel_size[0] + pc_range[0],
                     (coords[:, 1] + 0.5) * voxel_size[1] + pc_range[1]], 1)


def strided(n_total, n):
    return list(range(0, n_total, max(1, n_total // n)))[:n]


def class_counts(gt_boxes, n_classes):
    """Boxes per class (labels 1..n in gt_boxes[:, 7], after the processor; gt_names is misaligned there)."""
    lab = np.zeros(0, int) if gt_boxes is None or len(gt_boxes) == 0 else gt_boxes[:, 7].astype(int)
    return [int(np.sum(lab == k + 1)) for k in range(n_classes)]


def car_points(d):
    """Points inside each Car training box (label 1) of one processed frame."""
    b = d.get('gt_boxes', None)
    if b is None or len(b) == 0 or not np.any(b[:, 7] == 1):
        return []
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    return roiaware_pool3d_utils.points_in_boxes_cpu(d['points'][:, :3], b[b[:, 7] == 1][:, :7]).sum(1).tolist()


def summarise(per_frame):
    a = np.asarray(per_frame, dtype=np.float64)
    return dict(frames=len(a), mean=a.mean(0).tolist(), per_frame_total_0_70=a[:, :int(DECISION_MAX // 5)].sum(1).tolist())


def reading(lat, den, tgt):
    """The pre-declared reading: do the lattice and density arms feed the detector a matched count?"""
    k = int(DECISION_MAX // 5)
    lt, dt, tt = (np.asarray(x['mean'][:k]) for x in (lat, den, tgt))
    frame_ratio = lt.sum() / dt.sum()
    counted = tt / tt.sum() >= MIN_BIN_SHARE
    bin_ratio = np.where(dt > 0, lt / np.maximum(dt, 1e-9), np.inf)
    outside = [int(i) for i in np.flatnonzero(counted & ((bin_ratio < BIN_BAND[0]) | (bin_ratio > BIN_BAND[1])))]
    matched = FRAME_BAND[0] <= frame_ratio <= FRAME_BAND[1] and not outside
    return dict(frame_ratio=float(frame_ratio), bins_outside=outside, matched=bool(matched))


def measure(cfg_file, n, out, block=None):
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.datasets.point_calibration import (calibration_reference, calibration_target_config,
                                                  link_point_calibration, source_data_config)
    from pcdet.utils import common_utils

    cfg = EasyDict()
    cfg_from_yaml_file(cfg_file, cfg)
    logger = common_utils.create_logger()
    dc = source_data_config(cfg, block)   # DATA_CONFIG, the single DATA_CONFIGS entry (item 37b), or the named one (item 127)
    src, _, _ = build_dataloader(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                 logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    tcfg, split = calibration_target_config(cfg.DATA_CONFIG_TAR)
    tgt, _, _ = build_dataloader(dataset_cfg=tcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                 logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY'))
    calibrated = bool(dc.get('HIST_DIST_ON_THE_FLY', False))
    if calibrated:
        reference, pc_range = calibration_reference(dc, src, tgt, logger=logger)   # as train.py
        link_point_calibration(src, reference, num_frames=dc.get('HIST_DIST_FRAMES', 1000),
                               num_bins=dc.get('HIST_DIST_BINS', 50), max_dist=dc.get('HIST_DIST_MAX_DIST', 75.0),
                               logger=logger, fov_degree=dc.get('HIST_DIST_FOV_DEGREE', None),
                               fov_heading=dc.get('HIST_DIST_FOV_HEADING', 0.0),
                               skip_point_budget=dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
    np.random.seed(0)
    res = dict(cfg=cfg_file, block=block, calibrated=calibrated, target_split=split, edges=EDGES.tolist(),
               reference=dc.get('HIST_DIST_REFERENCE_CFG', None), reference_block=dc.get('HIST_DIST_REFERENCE_BLOCK', None),
               in_grid=bool(dc.get('HIST_DIST_IN_GRID', False)))
    for side, ds in (('source', src), ('target', tgt)):
        pts, pts_all, vox, boxes, car_pts = [], [], [], [], []
        for j, i in enumerate(strided(len(ds), n)):
            d = ds[i]
            pts.append(bin_counts(in_voxel_range(d['points'], ds.point_cloud_range)[:, :2]))
            pts_all.append(bin_counts(d['points'][:, :2]))
            vox.append(bin_counts(voxel_xy(d['voxel_coords'], ds.data_processor.voxel_size, ds.point_cloud_range)))
            if side == 'source':   # the training targets beside the counts (item 127, bug-prevention rule 4)
                boxes.append(class_counts(d.get('gt_boxes', None), len(cfg.CLASS_NAMES)))
                car_pts.extend(car_points(d))
            if j % 50 == 0:
                logger.info('%s %s frame %d / %d' % (cfg_file, side, j, n))
        res[side] = dict(points=summarise(pts), points_all=summarise(pts_all), voxels=summarise(vox))
        if side == 'source':
            res[side]['boxes_per_frame'] = {c: float(np.mean([b[k] for b in boxes])) for k, c in enumerate(cfg.CLASS_NAMES)}
            res[side]['car_points_median'] = float(np.median(car_pts)) if car_pts else None
            res[side]['car_boxes_under_5_points_share'] = float(np.mean(np.asarray(car_pts) < 5)) if car_pts else None
    with open(out, 'w') as f:
        json.dump(res, f)
    logger.info('wrote %s' % out)


def report(lat_path, den_path, label=''):
    lat, den = (json.load(open(p)) for p in (lat_path, den_path))
    print(f'\n## {label or lat_path}\nlattice {lat["cfg"]}\ndensity {den["cfg"]} (calibrated {den["calibrated"]})\n')
    for unit in ('points', 'points_all', 'voxels'):
        rows = [('target', den['target'][unit]), ('lattice', lat['source'][unit]), ('density', den['source'][unit])]
        print(f'{unit} per frame | ' + ' | '.join(f'{int(a)}-{int(a) + 5}' for a in EDGES[:-1]) + ' | 0-70 |')
        print('|---' * (len(EDGES) + 1) + '|')
        for name, s in rows:
            m = np.asarray(s['mean'])
            print(f'| {name} | ' + ' | '.join(f'{v:.0f}' for v in m) + f' | {m[:14].sum():.0f} |')
        t, l, d = (np.asarray(s['mean']) for _, s in rows)
        for name, a, b in (('lattice / target', l, t), ('density / target', d, t), ('lattice / density', l, d)):
            print(f'| {name} | ' + ' | '.join(f'{x / max(y, 1e-9):.2f}' for x, y in zip(a, b))
                  + f' | {a[:14].sum() / max(b[:14].sum(), 1e-9):.2f} |')
        r = reading(lat['source'][unit], den['source'][unit], den['target'][unit])
        print(f'\n{unit}: lattice / density per frame (0-70 m) {r["frame_ratio"]:.2f}, bins outside {BIN_BAND}: '
              f'{[f"{5 * i}-{5 * i + 5}" for i in r["bins_outside"]]} -> {"MATCHED" if r["matched"] else "DIFFER"}\n')


def gate(lat_path, den_path):
    """0 if the pre-declared reading of the in-grid points reads MATCHED, else 1 (the report's verdict as an exit code)."""
    lat, den = (json.load(open(p)) for p in (lat_path, den_path))
    r = reading(lat['source']['points'], den['source']['points'], den['target']['points'])
    print('gate %s / %s: lattice / density per frame (0-70 m) %.3f, bins outside %s: %s -> %s'
          % (lat['cfg'], den['cfg'], r['frame_ratio'], BIN_BAND, [f'{5 * i}-{5 * i + 5}' for i in r['bins_outside']],
             'MATCHED' if r['matched'] else 'DIFFER'))
    return 0 if r['matched'] else 1


if __name__ == '__main__':
    if sys.argv[1] == 'gate':
        sys.exit(gate(sys.argv[2], sys.argv[3]))
    if sys.argv[1] == 'measure':
        measure(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
    elif sys.argv[1] == 'report':
        report(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
