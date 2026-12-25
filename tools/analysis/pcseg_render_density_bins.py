"""Label-free TRAIN-split point counts per range bin of P1's S3b render caches, and the DENSITY rate file of the
equal-density control b0d (experiments_md episodes/20261225_01 §2.1 and 20261225_17 §7 step 2).

Why. The lines row b1 (PandarGT re-rendered onto Pandar64's ring lattice, cache `gt_on_p64ring`) changes the scan
pattern AND brings the in-cone density down to about a quarter, as the density row a1 does. So term b0 - b1 is a
"scan pattern and density" cost. The control b0d is b0 (PandarGT re-rendered onto its own rays, cache `gt_on_gtrays`)
thinned at random to b1's in-cone density per range bin:
    b0 - b0d = the density step,   b0d - b1 = the scan-pattern step at equal density.
b0d needs no new code: FACTOR_SWAP {RENDER: {CACHE: gt_on_gtrays}, DENSITY: {RATES: <the file written here>}}.

Choices, fixed before any count (copied from a1's; nothing is tuned, no model result is read):
  - bins, range, cone and guard are a1's: planar range about the sensor xy origin, 0..300 m in 200 bins
    (pcseg_factor_stats.MAX_DIST / NUM_BINS), the config's EVAL.CONE, and factor_ops.density_rates_from_histograms
    with min_fraction 0.01 (a bin below 1 % of either side's mean bin keeps rate 1);
  - rate[b] = min(1, rho_b1(b) / rho_b0(b)), rho = in-cone points per frame per bin over the TRAIN frames that carry
    semseg (pcseg's train set, 45 sequences);
  - thinning is pcseg.factor_ops DENSITY, unchanged: a frame-keyed fixed draw, applied by radius to every point.

Phase 1 counts b0 and b1 per bin, in the cone and over all azimuths. Phase 2 applies the written rate file to every
b0 frame through FactorOps, the code the training row will run, and counts what is kept (b0d). The summary sets these
beside the unrendered PandarGT cloud and a1's expected count (from pcseg_factor_stats / pcseg_factor_tables outputs).

Both phases also count occupied 0.05 m voxels (the network's input): equal points per bin need not mean equal voxels,
because ring points sit close together along a ring. Reported only; the rate matches points, as a1's does.

Only the caches' `xyz` arrays are read: no lidar file, no annotation, no label. The rate file is never overwritten
(a new rule goes into a new file name).

    python3 analysis/pcseg_render_density_bins.py --cfg cfgs/pcseg/spunet-pandasetgt.yaml \
        --out_dir /home/koyama/data/pcseg/factor_stats --workers 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
sys.path.insert(0, REPO)
from analysis.pcseg_factor_stats import MAX_DIST, NUM_BINS, git, provenance, sha256  # noqa: E402

MIN_HIST_BIN_FRACTION = 0.01          # a1's guard (pcseg_factor_tables.MIN_HIST_BIN_FRACTION)
CACHE_ROOT = '/home/koyama/data/pcseg/render_cache/v1'
CACHES = {'b0': 'gt_on_gtrays', 'b1': 'gt_on_p64ring'}
DEVICE = 1                            # PandarGT: both caches render device 1
RATE_FILE = 'b0d_density_rate_gtrays_to_p64ring.json'
OUT_PREFIX = 'p1_render_density_bins'
BANDS = (0.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 300.0)   # reporting only
A1_STATS = '/home/koyama/data/pcseg/factor_stats/p1_train_stats.npz'
A1_RATES = '/home/koyama/data/pcseg/factor_stats/a1_density_rate_pandargt_to_pandar64.json'
CODE_FILES = ('tools/analysis/pcseg_render_density_bins.py', 'pcseg/factor_ops.py', 'pcseg/render_cache.py',
              'pcseg/grid_sample.py')


def cloud_counts(xyz, shift, cone, keep=None):
    """Points per range bin of one cached cloud: (in cone [NUM_BINS], all azimuths [NUM_BINS]). `xyz` is the cache's
    array (read_frame's ego frame, no SHIFT_COOR); the range and the cone are taken as PandasetSeg.load and FactorOps
    take them (coord = xyz + shift). `keep`: optional index of the points to count."""
    from pcseg.factor_ops import cone_keep, planar_range, range_bins
    coord = np.asarray(xyz, dtype=np.float32) + shift
    if keep is not None:
        coord = coord[keep]
    b = range_bins(planar_range(coord, shift), MAX_DIST, NUM_BINS)
    inc = cone_keep(coord, shift, *cone)
    return np.bincount(b[inc], minlength=NUM_BINS), np.bincount(b, minlength=NUM_BINS)


def voxel_counts(xyz, shift, cone, grid_size, key, keep=None):
    """In-cone occupied voxels per range bin [NUM_BINS]: the cloud after the loader's own GridSample (one point per
    voxel, evaluation's frame-keyed draw, no augmentation), each voxel counted at its representative's range. A
    DIAGNOSTIC: b0d matches POINTS per bin (a1's rule); this shows what the match leaves on the network's input."""
    from pcseg.grid_sample import grid_sample
    from pcseg.pandaset_seg import key_seed
    base = np.arange(len(xyz)) if keep is None else np.asarray(keep)
    coord = np.asarray(xyz, dtype=np.float32)[base] + shift
    idx, _, _ = grid_sample(coord, grid_size, np.random.default_rng(key_seed(key)))
    return cloud_counts(xyz, shift, cone, keep=base[idx])[0]


def rate_record(rho_b0, rho_b1):
    """b0d's keep rate per bin and the bins where a1's guard changed it. rho_*: in-cone points per frame per bin."""
    from pcseg.factor_ops import density_rates_from_histograms
    rho_b0 = np.asarray(rho_b0, dtype=np.float64)
    rho_b1 = np.asarray(rho_b1, dtype=np.float64)
    rate = density_rates_from_histograms(rho_b0, rho_b1, MIN_HIST_BIN_FRACTION)
    plain = np.where(rho_b0 > 0, np.minimum(1.0, rho_b1 / np.maximum(rho_b0, 1e-300)), 1.0)
    guarded = np.flatnonzero(~np.isclose(rate, plain, rtol=1e-9, atol=1e-12))
    return np.asarray(rate, dtype=np.float64), guarded


def rate_file_record(rho_b0, rho_b1, cone, prov):
    """The DENSITY RATES file of b0d, in the format pcseg.factor_ops._Density reads (a1's file format)."""
    rate, guarded = rate_record(rho_b0, rho_b1)
    edges = np.linspace(0.0, MAX_DIST, NUM_BINS + 1)
    return {'kind': 'pcseg_density_rate', 'arm': 'b0d', 'apply_to_device': DEVICE,
            'apply_to_cache': CACHES['b0'], 'reference_cache': CACHES['b1'],
            'max_dist': MAX_DIST, 'num_bins': NUM_BINS, 'bin_edges_m': edges.tolist(), 'rate': rate.tolist(),
            'rho_apply_per_frame': np.asarray(rho_b0, dtype=np.float64).tolist(),
            'rho_reference_per_frame': np.asarray(rho_b1, dtype=np.float64).tolist(),
            'min_hist_bin_fraction': MIN_HIST_BIN_FRACTION, 'guarded_bins': guarded.tolist(), 'cone': list(cone),
            'note': 'rate[b] = min(1, rho_reference / rho_apply) by detection per_bin_sample_rate (a1 rule); rho = '
                    'in-cone points per frame per planar range bin of the TRAIN split of each render cache; applied '
                    'by radius to every point of the b0 render, in the cone or not',
            'provenance': prov}


def _cache_xyz(kind, seq, frame):
    with np.load(os.path.join(CACHE_ROOT, CACHES[kind], seq, '%02d.npz' % frame)) as z:
        return z['xyz']


def _count_sequence(job):
    """Phase 1: per cache kind, the summed (cone, all, voxel) histograms and per-frame (points, in cone, in-cone voxels)
    of one sequence."""
    from pcseg.pandaset_seg import N_FRAMES, frame_key
    seq, shift, cone, limit, grid = job
    out = {}
    for kind in CACHES:
        h_cone = np.zeros(NUM_BINS, dtype=np.int64)
        h_all = np.zeros(NUM_BINS, dtype=np.int64)
        h_vox = np.zeros(NUM_BINS, dtype=np.int64)
        rows = []
        for frame in range(N_FRAMES if limit is None else min(limit, N_FRAMES)):
            xyz = _cache_xyz(kind, seq, frame)
            c, a = cloud_counts(xyz, shift, cone)
            v = voxel_counts(xyz, shift, cone, grid, frame_key(seq, frame))
            h_cone += c
            h_all += a
            h_vox += v
            rows.append([int(a.sum()), int(c.sum()), int(v.sum())])
        out[kind] = (h_cone, h_all, h_vox, rows)
    return seq, out


def _thin_sequence(job):
    """Phase 2: b0 thinned by the rate file through FactorOps (the training row's code path), counted as phase 1."""
    from pcseg.factor_ops import FactorOps
    from pcseg.pandaset_seg import N_FRAMES, frame_key
    seq, shift, cone, limit, grid, rate_path = job
    ops = FactorOps({'DENSITY': {'RATES': rate_path}}, DEVICE, shift)
    h_cone = np.zeros(NUM_BINS, dtype=np.int64)
    h_all = np.zeros(NUM_BINS, dtype=np.int64)
    h_vox = np.zeros(NUM_BINS, dtype=np.int64)
    rows = []
    for frame in range(N_FRAMES if limit is None else min(limit, N_FRAMES)):
        xyz = _cache_xyz('b0', seq, frame)
        coord = np.asarray(xyz, dtype=np.float32) + shift
        idx, _ = ops(coord, np.zeros(len(coord), dtype=np.float32), frame_key(seq, frame))
        c, a = cloud_counts(xyz, shift, cone, keep=idx)
        v = voxel_counts(xyz, shift, cone, grid, frame_key(seq, frame), keep=idx)
        h_cone += c
        h_all += a
        h_vox += v
        rows.append([int(a.sum()), int(c.sum()), int(v.sum())])
    return seq, (h_cone, h_all, h_vox, rows)


def _map(fn, jobs, workers):
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(workers) as pool:
            return pool.map(fn, jobs, chunksize=1)
    return [fn(j) for j in jobs]


def band_table(per_frame, edges):
    """Per reporting band: in-cone points per frame of every row in `per_frame` ({name: [NUM_BINS] array})."""
    edges = np.asarray(edges)
    centre = (np.arange(NUM_BINS) + 0.5) * MAX_DIST / NUM_BINS
    band = np.clip(np.searchsorted(edges, centre, side='right') - 1, 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        m = band == k
        rows.append({'band_m': [float(edges[k]), float(edges[k + 1])],
                     **{name: float(np.asarray(v)[m].sum()) for name, v in per_frame.items()}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True, help="PandarGT's P1 config (ROOT, SPLITS.train, SHIFT_COOR, EVAL.CONE)")
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit_sequences', type=int, default=None, help='quick checks only')
    ap.add_argument('--limit_frames', type=int, default=None, help='quick checks only')
    a = ap.parse_args()
    os.chdir(TOOLS)
    import train_seg
    from pcseg.pandaset_seg import has_semseg
    cfg = train_seg.load_cfg(a.cfg)
    d = cfg.DATA
    if int(d.LIDAR_DEVICE) != DEVICE:
        raise ValueError('%s reads device %s; the caches render device %d' % (a.cfg, d.LIDAR_DEVICE, DEVICE))
    shift = np.asarray(d.SHIFT_COOR, dtype=np.float32)
    cone = (float(cfg.EVAL.CONE.FOV_DEG), float(cfg.EVAL.CONE.get('HEADING_DEG', 0.0)))
    grid = float(d.GRID_SIZE)
    seqs = [s for s in d.SPLITS.train if has_semseg(d.ROOT, s)]
    if a.limit_sequences:
        seqs = seqs[:a.limit_sequences]
    quick = bool(a.limit_sequences or a.limit_frames)
    rate_path = os.path.join(a.out_dir, RATE_FILE)
    if os.path.exists(rate_path):
        raise FileExistsError('%s exists; a rate file is never overwritten' % rate_path)
    os.makedirs(a.out_dir, exist_ok=True)
    manifests = {k: sha256(os.path.join(CACHE_ROOT, v, 'manifest.json')) for k, v in CACHES.items()}
    t0 = time.time()

    # --- phase 1: b0 and b1 per bin ---
    res = _map(_count_sequence, [(s, shift, cone, a.limit_frames, grid) for s in seqs], a.workers)
    hist, rows = {}, {}
    for kind in CACHES:
        hist[kind + '_cone'] = sum(r[1][kind][0] for r in res)
        hist[kind + '_all'] = sum(r[1][kind][1] for r in res)
        hist[kind + '_vox'] = sum(r[1][kind][2] for r in res)
        rows[kind] = np.asarray([x for r in res for x in r[1][kind][3]], dtype=np.int64)
    frames = len(rows['b0'])
    rho = {k: hist[k + '_cone'] / frames for k in CACHES}
    prov = provenance({'sequences': seqs, 'split': 'train', 'frames': frames, 'cfg': a.cfg, 'quick_check': quick,
                       'labels_read': 'none (only the render caches xyz arrays)', 'cache_root': CACHE_ROOT,
                       'caches': CACHES, 'cache_manifest_sha256': manifests})
    prov['uncommitted'] = git('status', '--porcelain', '--', *CODE_FILES)
    prov['sha256'] = {f: sha256(os.path.join(REPO, f)) for f in CODE_FILES}
    record = rate_file_record(rho['b0'], rho['b1'], cone, prov)
    rate, guarded = np.asarray(record['rate']), np.asarray(record['guarded_bins'], dtype=np.int64)
    edges = np.asarray(record['bin_edges_m'])
    with open(rate_path, 'w') as f:
        json.dump(record, f, indent=1)

    # --- phase 2: b0 thinned by that file, through FactorOps ---
    res2 = _map(_thin_sequence, [(s, shift, cone, a.limit_frames, grid, rate_path) for s in seqs], a.workers)
    hist['b0d_cone'] = sum(r[1][0] for r in res2)
    hist['b0d_all'] = sum(r[1][1] for r in res2)
    hist['b0d_vox'] = sum(r[1][2] for r in res2)
    rows['b0d'] = np.asarray([x for r in res2 for x in r[1][3]], dtype=np.int64)

    # --- summary: beside the unrendered PandarGT cloud and a1's expected count ---
    per_frame = {k: hist[k + '_cone'] / frames for k in ('b0', 'b1', 'b0d')}
    extra = {}
    if not quick and os.path.isfile(A1_STATS) and os.path.isfile(A1_RATES):
        s = np.load(A1_STATS)
        with open(A1_RATES) as f:
            a1 = json.load(f)
        per_frame['raw_gt'] = s['hist_density_d1'] / int(s['frames'])
        per_frame['a1_expected'] = per_frame['raw_gt'] * np.asarray(a1['rate'])
        per_frame['raw_p64'] = s['hist_density_d0'] / int(s['frames'])
        extra = {'a1_stats_sha256': sha256(A1_STATS), 'a1_rates_sha256': sha256(A1_RATES),
                 'a1_stats_frames': int(s['frames'])}
    tot = {k: float(v.sum()) for k, v in per_frame.items()}
    open_bins = np.setdiff1d(np.arange(NUM_BINS), guarded)
    busy = open_bins[per_frame['b1'][open_bins] * frames >= 10000]     # bins with >= 10,000 b1 points in the split
    dev = per_frame['b0d'][busy] / per_frame['b1'][busy] - 1.0 if len(busy) else np.zeros(1)
    summary = {
        'frames': frames, 'sequences': len(seqs), 'cone': list(cone), 'shift_coor': shift.tolist(),
        'in_cone_points_per_frame': tot,
        'ratios': {'b1_over_b0': tot['b1'] / tot['b0'], 'b0d_over_b0': tot['b0d'] / tot['b0'],
                   'b0d_over_b1': tot['b0d'] / tot['b1'],
                   **({'b0_over_raw_gt': tot['b0'] / tot['raw_gt'], 'b1_over_raw_gt': tot['b1'] / tot['raw_gt'],
                       'a1_over_raw_gt': tot['a1_expected'] / tot['raw_gt'],
                       'b0d_over_raw_gt': tot['b0d'] / tot['raw_gt']} if 'raw_gt' in tot else {})},
        'all_azimuth_points_per_frame': {k: float(hist[k + '_all'].sum()) / frames for k in ('b0', 'b1', 'b0d')},
        'rate': {'min': float(rate.min()), 'max': float(rate.max()), 'bins_at_1': int((rate >= 1.0).sum()),
                 'guarded_bins': int(len(guarded)),
                 'b0_points_per_frame_in_guarded_bins': float(per_frame['b0'][guarded].sum()),
                 'b1_points_per_frame_in_guarded_bins': float(per_frame['b1'][guarded].sum())},
        'b0d_vs_b1_per_bin': {'bins_compared': int(len(busy)), 'max_abs_relative_difference': float(np.abs(dev).max()),
                              'rule': 'unguarded bins with >= 10,000 b1 in-cone points in the split'},
        'bands': band_table(per_frame, BANDS),
        'voxels': {'grid_size_m': grid, 'note': 'diagnostic, in cone, after GridSample; not matched by the rate',
                   'per_frame': {k: float(hist[k + '_vox'].sum()) / frames for k in ('b0', 'b1', 'b0d')},
                   'b0d_over_b1': float(hist['b0d_vox'].sum() / hist['b1_vox'].sum()),
                   'bands': band_table({k: hist[k + '_vox'] / frames for k in ('b0', 'b1', 'b0d')}, BANDS)},
        'per_frame_in_cone_p5_p50_p95': {k: [float(np.percentile(rows[k][:, 1], q)) for q in (5, 50, 95)]
                                         for k in ('b0', 'b1', 'b0d')},
        'rate_file': rate_path, 'rate_file_sha256': sha256(rate_path), 'seconds': time.time() - t0,
        'provenance': {**prov, **extra},
    }
    out = os.path.join(a.out_dir, OUT_PREFIX)
    np.savez(out + '.npz', rate=rate, guarded_bins=guarded, bin_edges_m=edges, frames=frames,
             **{'hist_' + k: v for k, v in hist.items()}, **{'rows_' + k: v for k, v in rows.items()},
             **{'per_frame_' + k: v for k, v in per_frame.items()})
    summary['npz_sha256'] = sha256(out + '.npz')
    with open(out + '.json', 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'provenance'}, indent=1))


if __name__ == '__main__':
    main()
