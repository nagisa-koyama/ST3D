"""Occupied voxels and points per occupied voxel in the training inputs of the lattice swaps (experiments_md 20261003_05
§5 item 133 V; design fixed 2026-12-18 13:10 JST, before any number). CPU, ANALYSIS, descriptive (no decision rule).

For one training configuration (O, h^lat = P, h^eq = L or h^den = C1 of KITTI, Waymo or PandaSet-64), the SOURCE train
split in training mode, built and calibrated as analysis/arm_point_count_bins.py builds it (a config with
HIST_DIST_ON_THE_FLY gets its density calibration installed as train.py does). Two views of the same strided frames:
  as_trained   augmentation on, the count gate's view;
  aug_off      the augmentor's queue emptied (point_calibration._augmentation_off), so rows pair frame by frame.
Counted after the full __getitem__ (range cut, thinning, recount, voxelisation), per frame:
  - points inside the full POINT_CLOUD_RANGE (x, y AND z; the points the voxel generator takes), per 10-m bin and per
    1.5-m bin (the bins h^eq is matched in) of horizontal range from the (shifted) origin;
  - occupied voxels at the config's VOXEL_SIZE, counted from those points (uncapped), per 10-m bin of the voxel centre;
  - points per occupied voxel, pooled over frames as a histogram per 10-m bin (uncapped; the generator keeps at most
    MAX_POINTS_PER_VOXEL of them, so the share above it is reported too);
  - the voxel generator's own voxel count, as a check that the count above is the detector's.
The last bin of each grid is open (radii beyond 70 m, or beyond 73.5 m, inclusive of the grid's corners).
A calibrated config also writes its per-bin sample rates (data_processor.per_bin_sample_rate), which item 133 M copies
into its evaluation-only RANGE_KEEP.

    python analysis/item133_voxel_stats.py measure <cfg> <frames> <out.json>
    python analysis/item133_voxel_stats.py report <label> <O.json> <P.json> <L.json> <C1.json>

Tests: tests/test_item133_voxel_stats.py.
"""
import json
import sys

import numpy as np

EDGES10 = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, np.inf])      # 8 bins, the last open
EDGES15 = np.append(np.arange(0.0, 75.0, 1.5), np.inf)                           # 50 bins, the last open
PPV_MAX = 256                     # points-per-voxel histogram length; larger counts go into the last cell
MATCH_BAND = (0.8, 1.25)          # the tolerance the manuscript states for h^eq's bins
MIN_BIN_SHARE = 0.01              # bins holding >= 1 % of h^lat's in-grid points are read


def in_grid(points, pc_range):
    lo, hi = np.asarray(pc_range[:3]), np.asarray(pc_range[3:6])
    return points[np.all((points[:, :3] >= lo) & (points[:, :3] < hi), axis=1)]


def radius_bins(xy, edges):
    """Bin index of each horizontal radius; the last edge is open (np.inf)."""
    r = np.hypot(xy[:, 0], xy[:, 1])
    return np.clip(np.searchsorted(edges, r, side='right') - 1, 0, len(edges) - 2)


def occupancy(points, voxel_size, pc_range):
    """(voxel centre xy, points per voxel) of the occupied voxels of in-grid points, uncapped."""
    if len(points) == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    lo, vs = np.asarray(pc_range[:3], dtype=np.float64), np.asarray(voxel_size, dtype=np.float64)
    n = np.round((np.asarray(pc_range[3:6]) - lo) / vs).astype(np.int64)
    idx = np.floor((points[:, :3].astype(np.float64) - lo) / vs).astype(np.int64)
    idx = np.minimum(np.maximum(idx, 0), n - 1)
    lin = idx[:, 0] + n[0] * (idx[:, 1] + n[1] * idx[:, 2])
    u, counts = np.unique(lin, return_counts=True)
    ix, iy = u % n[0], (u // n[0]) % n[1]
    centre = np.stack([(ix + 0.5) * vs[0] + lo[0], (iy + 0.5) * vs[1] + lo[1]], 1)
    return centre, counts


def frame_stats(points, voxel_size, pc_range):
    """Per-frame counts: points per 10-m and 1.5-m bin, occupied voxels per 10-m bin, ppv histogram per 10-m bin."""
    p = in_grid(points, pc_range)
    pts10 = np.bincount(radius_bins(p, EDGES10), minlength=len(EDGES10) - 1)
    pts15 = np.bincount(radius_bins(p, EDGES15), minlength=len(EDGES15) - 1)
    centre, counts = occupancy(p, voxel_size, pc_range)
    vb = radius_bins(centre, EDGES10)
    vox10 = np.bincount(vb, minlength=len(EDGES10) - 1)
    hist = np.zeros((len(EDGES10) - 1, PPV_MAX + 1), dtype=np.int64)
    np.add.at(hist, (vb, np.minimum(counts, PPV_MAX)), 1)
    return dict(points10=pts10, points15=pts15, voxels10=vox10, ppv_hist=hist, voxels=int(len(counts)))


def hist_quantiles(h, qs=(0.1, 0.5, 0.9)):
    """Quantiles of an integer-valued distribution given as counts per value (h[k] = how many take value k)."""
    total = h.sum()
    if total == 0:
        return [float('nan')] * len(qs)
    c = np.cumsum(h) / total
    return [float(np.searchsorted(c, q, side='left')) for q in qs]


def match_reading(p15_mean, l15_mean):
    """h^eq / h^lat per 1.5-m bin on mean in-grid points: bins read, min, max, share of h^lat's points outside the band."""
    p, l_ = np.asarray(p15_mean, dtype=np.float64), np.asarray(l15_mean, dtype=np.float64)
    read = p / max(p.sum(), 1e-12) >= MIN_BIN_SHARE
    ratio = np.where(p > 0, l_ / np.maximum(p, 1e-12), np.nan)
    out = read & ((ratio < MATCH_BAND[0]) | (ratio > MATCH_BAND[1]))
    return dict(bins_read=int(read.sum()), ratio_min=float(np.nanmin(ratio[read])), ratio_max=float(np.nanmax(ratio[read])),
                share_outside=float(p[out].sum() / max(p.sum(), 1e-12)), ratio=ratio.tolist())


def measure(cfg_file, n, out):
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.datasets.point_calibration import (_augmentation_off, calibration_reference, calibration_target_config,
                                                  link_point_calibration, source_data_config)
    from pcdet.utils import common_utils
    from arm_point_count_bins import strided

    cfg = EasyDict()
    cfg_from_yaml_file(cfg_file, cfg)
    logger = common_utils.create_logger()
    dc = source_data_config(cfg, None)
    src, _, _ = build_dataloader(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                 logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    calibrated = bool(dc.get('HIST_DIST_ON_THE_FLY', False))
    res = dict(cfg=cfg_file, calibrated=calibrated, frames_total=len(src), edges10=EDGES10[:-1].tolist(),
               edges15=EDGES15[:-1].tolist(), lidar_indices=dc.get('LIDAR_INDICES', None))
    if calibrated:
        tcfg, _ = calibration_target_config(cfg.DATA_CONFIG_TAR)
        tgt, _, _ = build_dataloader(dataset_cfg=tcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                     logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY'))
        reference, pc_range = calibration_reference(dc, src, tgt, logger=logger)   # as train.py
        link_point_calibration(src, reference, num_frames=dc.get('HIST_DIST_FRAMES', 1000),
                               num_bins=dc.get('HIST_DIST_BINS', 50), max_dist=dc.get('HIST_DIST_MAX_DIST', 75.0),
                               logger=logger, fov_degree=dc.get('HIST_DIST_FOV_DEGREE', None),
                               fov_heading=dc.get('HIST_DIST_FOV_HEADING', 0.0),
                               skip_point_budget=dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
        rate = np.asarray(src.data_processor.per_bin_sample_rate(), dtype=np.float64)
        res['rates'] = dict(rate=rate.tolist(), max_dist=float(src.data_processor.hist_max_dist), bins=len(rate),
                            reference=dc.get('HIST_DIST_REFERENCE_CFG', None), in_grid=bool(dc.get('HIST_DIST_IN_GRID', False)))
        logger.info('item133 rates: %s' % np.array2string(rate, precision=4, max_line_width=200))
    vs, pcr = src.data_processor.voxel_size, src.point_cloud_range
    vox_cfg = [p for p in dc.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels'][0]
    res['voxel_size'], res['pc_range'], res['max_points_per_voxel'] = list(map(float, vs)), list(map(float, pcr)), \
        int(vox_cfg.MAX_POINTS_PER_VOXEL)
    frames = strided(len(src), n)
    res['frame_indices'] = frames
    for view in ('as_trained', 'aug_off'):
        np.random.seed(0)
        acc = dict(points10=[], points15=[], voxels10=[], voxels=[], gen_voxels=[])
        hist = np.zeros((len(EDGES10) - 1, PPV_MAX + 1), dtype=np.int64)
        for j, i in enumerate(frames):
            if view == 'aug_off':
                with _augmentation_off(src):
                    d = src[i]
            else:
                d = src[i]
            s = frame_stats(d['points'], vs, pcr)
            for k in ('points10', 'points15', 'voxels10'):
                acc[k].append(s[k].tolist())
            acc['voxels'].append(s['voxels'])
            acc['gen_voxels'].append(int(len(d['voxel_coords'])))
            hist += s['ppv_hist']
            if j % 100 == 0:
                logger.info('%s %s frame %d / %d' % (cfg_file, view, j, len(frames)))
        acc['ppv_hist'] = hist.tolist()
        res[view] = acc
    with open(out, 'w') as f:
        json.dump(res, f)
    logger.info('wrote %s' % out)


def _q(a, axis=0):
    return np.percentile(np.asarray(a, dtype=np.float64), [10, 50, 90], axis=axis)


def report(label, *paths):
    rows = [json.load(open(p)) for p in paths]
    names = ['O', 'h^lat', 'h^eq', 'h^den'][:len(rows)]
    bins = ['%d-%d' % (a, a + 10) for a in EDGES10[:-2]] + ['70+']
    print('\n## %s\n' % label)
    for name, r in zip(names, rows):
        dev = max(float(np.max(np.abs(np.asarray(r[v]['voxels']) - np.asarray(r[v]['gen_voxels']))
                                / np.maximum(np.asarray(r[v]['gen_voxels']), 1))) for v in ('as_trained', 'aug_off'))
        print('- %s: `%s` (LIDAR_INDICES %s, voxel %s, cap %d, %d of %d frames; voxels counted here against the '
              'generator\'s, largest relative difference %.4f)'
              % (name, r['cfg'], r['lidar_indices'], r['voxel_size'], r['max_points_per_voxel'], len(r['frame_indices']),
                 r['frames_total'], dev))
    for view in ('as_trained', 'aug_off'):
        for unit, title in (('points10', 'points in the grid per frame'), ('voxels10', 'occupied voxels per frame')):
            print('\n%s, %s: median (P10-P90)\n' % (view, title))
            print('| row | ' + ' | '.join(bins) + ' | all |')
            print('|---' * (len(bins) + 2) + '|')
            for name, r in zip(names, rows):
                a = np.asarray(r[view][unit], dtype=np.float64)
                q, qa = _q(a), _q(a.sum(1))
                print('| %s | ' % name + ' | '.join('%.0f (%.0f-%.0f)' % (q[1, k], q[0, k], q[2, k]) for k in range(len(bins)))
                      + ' | %.0f (%.0f-%.0f) |' % (qa[1], qa[0], qa[2]))
        print('\n%s, points per occupied voxel: mean; median (P10-P90); share above the cap\n' % view)
        print('| row | ' + ' | '.join(bins) + ' |')
        print('|---' * (len(bins) + 1) + '|')
        for name, r in zip(names, rows):
            h, cap = np.asarray(r[view]['ppv_hist']), r['max_points_per_voxel']
            cells = []
            for k in range(len(bins)):
                p10, p50, p90 = hist_quantiles(h[k])
                above = h[k, cap + 1:].sum() / max(h[k].sum(), 1)
                mean = (h[k] * np.arange(h.shape[1])).sum() / max(h[k].sum(), 1)
                cells.append('%.2f; %.0f (%.0f-%.0f); %.1f%%' % (mean, p50, p10, p90, 100 * above))
            print('| %s | ' % name + ' | '.join(cells) + ' |')
    if len(rows) >= 3:
        p, l_ = rows[1], rows[2]
        m = match_reading(np.mean(p['as_trained']['points15'], 0), np.mean(l_['as_trained']['points15'], 0))
        print('\nAchieved match, h^eq / h^lat of mean in-grid points per 1.5-m bin (as trained): %d bins with >= 1 %% of '
              'h^lat\'s points, ratio %.3f to %.3f, share of h^lat\'s points in bins outside %s: %.2f %%'
              % (m['bins_read'], m['ratio_min'], m['ratio_max'], MATCH_BAND, 100 * m['share_outside']))
        print('Per bin: ' + ', '.join('%.1f-%s %.3f' % (a, '%.1f' % (a + 1.5) if a < 73.5 else 'inf', x)
                                      for a, x in zip(EDGES15[:-1], m['ratio'])))
        fp, fl = np.asarray(p['aug_off']['points10'], dtype=np.float64), np.asarray(l_['aug_off']['points10'], dtype=np.float64)
        assert p['frame_indices'] == l_['frame_indices'], 'the two rows did not read the same frames'
        print('\nPer-frame h^eq / h^lat of in-grid points per 10-m bin (augmentation off, same frames): median (P10-P90)\n')
        print('| ' + ' | '.join(bins) + ' | all |')
        print('|---' * (len(bins) + 1) + '|')
        cells = []
        for k in range(len(bins)):
            ok = fp[:, k] > 0
            q = _q(fl[ok, k] / fp[ok, k]) if ok.any() else [np.nan] * 3
            cells.append('%.2f (%.2f-%.2f)' % (q[1], q[0], q[2]))
        qa = _q(fl.sum(1) / np.maximum(fp.sum(1), 1))
        print('| ' + ' | '.join(cells) + ' | %.2f (%.2f-%.2f) |' % (qa[1], qa[0], qa[2]))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'measure':
        measure(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) > 1 and sys.argv[1] == 'report':
        report(sys.argv[2], *sys.argv[3:])
    else:
        sys.exit(__doc__)
