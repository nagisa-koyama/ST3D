"""The three tables of the N->W factor swaps on Waymo's TOP LiDAR (experiments_md episodes/20261231_05; pcseg/factor_ops.py, sensor
'waymo_top'). Label-free: TRAIN clouds only; of a label file only the two point counts are read.

  waymo_count_rate_top_to_nuslat.json        the same-density control: keep rate per range bin that leaves as many points as the
                                             scan-pattern row (tools/cfgs/pcseg/spunet-swap-waymo-pattern.yaml), counted here
                                             through the training reader. Rule and bins of Pandar64's n1d
                                             (pcseg_ring_density_bins.py): planar range, 0..300 m in 1.5 m bins, min_fraction 0.01.
  waymo_density_rate_top_to_nuscenes.json    nuScenes' density: the rates of detection's row C1, as T05 item 133 recomputed them
                                             (/home/koyama/data/item133/V/w_C1.json), capped at 1. Nothing is measured here.
  waymo_intensity_top_to_nuscenes_rings.npz  the TOP LiDAR's intensities onto nuScenes' distribution per range ring. Detection's
                                             table (nuscenes2waymo_rings.npz) pools all five LiDARs, so the TOP side is measured
                                             here; the nuScenes side is that file's histogram, and the construction is the same.

Phase 2 applies the written files through the same reader and reports what is left. No file is overwritten.

    python3 analysis/pcseg_waymo_swap_tables.py --out_dir /home/koyama/data/pcseg/factor_stats --frames 1000 --workers 8
"""
import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
sys.path.insert(0, REPO)
from analysis.pcseg_factor_stats import MAX_DIST, NUM_BINS, git, provenance, sha256  # noqa: E402
from analysis.pcseg_render_density_bins import BANDS, MIN_HIST_BIN_FRACTION, band_table, rate_record  # noqa: E402

ROWS = ('pattern', 'count', 'density', 'intensity')
CFG = 'cfgs/pcseg/spunet-swap-waymo-%s.yaml'
C1 = '/home/koyama/data/item133/V/w_C1.json'
NUS_TABLE = '/home/koyama/data/intensity_tables/nuscenes2waymo_rings.npz'
MIN_POINTS = 2000                       # detection's: a ring with fewer points on either side takes the all-range map
OUT_PREFIX = 'waymo_swap_tables'
CODE_FILES = ('tools/analysis/pcseg_waymo_swap_tables.py', 'pcseg/factor_ops.py', 'pcseg/waymo_seg.py', 'pcseg/grid_sample.py',
              'pcdet/datasets/waymo/waymo_rings.py', 'pcdet/datasets/intensity_calibration.py')


def reader(cfg, block):
    """The TRAIN set as the row reads it, without augmentation, with the block given (None: the oracle's cloud)."""
    import train_seg
    from pcseg.waymo_seg import WaymoSeg
    train = dict(train_seg._pair_data(cfg.DATA)[1])
    if block is not None:
        train['FACTOR_OPS'] = block
    return WaymoSeg(train, False)


def measure(ds, i, edges=None):
    """(points per bin, voxels per bin[, intensity histogram per ring]) of one frame."""
    from pcdet.datasets.intensity_calibration import NUM_LEVELS
    from pcseg.factor_ops import planar_range, range_bins
    from pcseg.grid_sample import grid_sample
    from pcseg.pandaset_seg import key_seed
    coord, inten, _, key = ds.load(i)
    r = planar_range(coord, ds.shift)
    b = range_bins(r, MAX_DIST, NUM_BINS)
    vox = grid_sample(coord, ds.grid_size, np.random.default_rng(key_seed(key)))[0]
    out = [np.bincount(b, minlength=NUM_BINS), np.bincount(b[vox], minlength=NUM_BINS)]
    if edges is not None:
        level = np.minimum((np.clip(inten[:, 0].astype(np.float64), 0, 1) * NUM_LEVELS).astype(np.int64), NUM_LEVELS - 1)
        ok = r < edges[-1]
        ring = np.searchsorted(edges, r[ok], side='right') - 1
        out.append(np.bincount(ring * NUM_LEVELS + level[ok], minlength=(len(edges) - 1) * NUM_LEVELS).reshape(-1, NUM_LEVELS))
    return out


def rows_found(ds, i, calib_path):
    """Laser rows recovered from the stored order, and whether they rise strictly (waymo_rings' own diagnostics)."""
    from pcdet.datasets.waymo.waymo_rings import top_beam_ids
    from pcseg.factor_ops import _top_calib
    from pcseg.waymo_seg import read_stored
    segment, frame = ds.frames[i]
    c = _top_calib(calib_path)[segment]
    d = top_beam_ids(read_stored(ds.root, ds.label_root, segment, frame, 'top')[:, :3], c['extrinsic'], c['inclinations'])[4]
    return d['rows'], d['strict']


def work(job):
    cfg, blocks, idxs, edges, calib = job
    sets = {k: reader(cfg, b) for k, b in blocks.items()}
    hist, inten, diag = {k: np.zeros((2, NUM_BINS), dtype=np.int64) for k in sets}, {}, []
    for i in idxs:
        for k, ds in sets.items():
            m = measure(ds, i, edges)
            hist[k] += np.stack(m[:2])
            inten[k] = inten.get(k, 0) + m[2]
        if calib:
            diag.append(rows_found(sets['raw'], i, calib))
    return hist, inten, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--frames', type=int, default=1000, help="detection's HIST_DIST_FRAMES")
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.chdir(TOOLS)
    import train_seg
    from pcdet.datasets.intensity_calibration import quantiles
    from pcseg.factor_ops import intensity_tables_from_histograms
    cfgs = {k: train_seg.load_cfg(CFG % k) for k in ROWS}
    block = {k: json.loads(json.dumps(cfgs[k].DATA.FACTOR_SWAP)) for k in ROWS}
    base = copy.deepcopy(cfgs['pattern'])
    paths = {'count': block['count']['DENSITY']['RATES'], 'density': block['density']['DENSITY']['RATES'],
             'intensity': block['intensity']['INTENSITY']['TABLE']}
    out = {k: os.path.join(a.out_dir, os.path.basename(p)) for k, p in paths.items()}
    for p in list(out.values()) + [os.path.join(a.out_dir, OUT_PREFIX + '.json')]:
        if os.path.exists(p):
            raise FileExistsError('%s exists; a table is never overwritten' % p)
    os.makedirs(a.out_dir, exist_ok=True)
    n = len(reader(base, None))
    idxs = np.linspace(0, n - 1, a.frames).round().astype(int)
    nus = np.load(NUS_TABLE)
    edges = np.asarray(nus['edges'], dtype=np.float64)
    t0 = time.time()

    def run(blocks, calib=None):
        with Pool(a.workers) as pool:
            res = pool.map(work, [(base, blocks, c.tolist(), edges, calib) for c in np.array_split(idxs, a.workers * 4)], chunksize=1)
        return ({k: sum(r[0][k] for r in res) for k in blocks}, {k: sum(r[1][k] for r in res) for k in blocks},
                [d for r in res for d in r[2]])

    hist, inten, diag = run({'raw': None, 'pattern': block['pattern']}, block['pattern']['RING']['TOP_CALIB'])
    rho = {k: h[0] / a.frames for k, h in hist.items()}
    prov = provenance({'split': 'train', 'frames_measured': a.frames, 'frames_in_split': n, 'cfgs': [CFG % k for k in ROWS],
                       'labels_read': 'none'})
    prov['uncommitted'] = git('status', '--porcelain', '--', *CODE_FILES)
    prov['sha256'] = {f: sha256(os.path.join(REPO, f)) for f in CODE_FILES}

    def write(path, rate, max_dist, **more):
        with open(path, 'x') as f:
            json.dump({'kind': 'pcseg_density_rate', 'apply_to_sensor': 'waymo_top', 'max_dist': max_dist, 'num_bins': len(rate),
                       'rate': [float(v) for v in rate], **more, 'provenance': prov}, f, indent=1)

    rate, guarded = rate_record(rho['raw'], rho['pattern'])
    write(out['count'], rate, MAX_DIST, arm='count', reference_cloud=block['pattern'], guarded_bins=guarded.tolist(),
          rho_apply_per_frame=rho['raw'].tolist(), rho_reference_per_frame=rho['pattern'].tolist(),
          min_hist_bin_fraction=MIN_HIST_BIN_FRACTION)
    with open(C1) as f:
        c1 = json.load(f)
    if not c1['cfg'].endswith('centerpoint-global-toponly-recount-waymo2nuscenes.yaml') or c1['lidar_indices'] != [0]:
        raise ValueError('%s is not detection\'s TOP-only density row: %s' % (C1, c1['cfg']))
    write(out['density'], np.minimum(c1['rates']['rate'], 1.0), float(c1['rates']['max_dist']), arm='density', source=C1,
          source_sha256=sha256(C1), source_cfg=c1['cfg'])
    from_q, to_q, own = intensity_tables_from_histograms(inten['raw'], nus['hist_src'], MIN_POINTS)
    np.savez(out['intensity'], edges=edges, from_q=from_q, to_q=to_q, from_step=0.0, from_sensor='waymo_top', to_sensor='nuscenes',
             hist_from=inten['raw'], hist_to=nus['hist_src'])

    moved = {'count': {'DENSITY': {'RATES': out['count']}}, 'density': {'DENSITY': {'RATES': out['density']}},
             'intensity': {'INTENSITY': {'TABLE': out['intensity']}}}
    h2, i2, _ = run(moved)
    hist.update(h2), inten.update(i2)
    names = list(hist)
    per = {k: hist[k][0] / a.frames for k in names}
    busy = np.setdiff1d(np.flatnonzero(hist['pattern'][0] >= 10000), guarded)
    dev = per['count'][busy] / per['pattern'][busy] - 1.0
    med = lambda h: [None if not r.sum() else float(quantiles(r, np.array([0.5]))[0]) for r in h]                  # noqa: E731
    summary = {'frames': a.frames, 'frames_in_split': n, 'seconds': time.time() - t0,
               'rows_recovered': {str(k): int(v) for k, v in zip(*np.unique([d[0] for d in diag], return_counts=True))},
               'rows_not_strict': int(sum(not d[1] for d in diag)),
               'points_per_frame': {k: float(v.sum()) for k, v in per.items()},
               'voxels_per_frame': {k: float(hist[k][1].sum()) / a.frames for k in names},
               'count_vs_pattern_per_bin': {'bins_compared': int(len(busy)), 'max_abs_relative_difference': float(np.abs(dev).max())},
               'guarded_bins': guarded.tolist(),
               'bands_points': band_table(per, BANDS), 'bands_voxels': band_table({k: hist[k][1] / a.frames for k in names}, BANDS),
               'intensity_edges_m': edges.tolist(), 'intensity_rings_with_own_map': [bool(v) for v in own],
               'intensity_median_per_ring': {'raw': med(inten['raw']), 'mapped': med(inten['intensity']), 'nuscenes': med(nus['hist_src'])},
               'files': {k: {'path': p, 'sha256': sha256(p)} for k, p in out.items()}, 'provenance': prov}
    np.savez(os.path.join(a.out_dir, OUT_PREFIX + '.npz'), edges=edges, **{'hist_' + k: v for k, v in hist.items()},
             **{'intensity_' + k: v for k, v in inten.items()})
    with open(os.path.join(a.out_dir, OUT_PREFIX + '.json'), 'x') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'provenance'}, indent=1))


if __name__ == '__main__':
    main()
