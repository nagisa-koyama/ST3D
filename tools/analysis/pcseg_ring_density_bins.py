"""Label-free TRAIN-split point counts per range bin of Pandar64 thinned to nuScenes' scan pattern, and the DENSITY rate
file of its same-density control n1d (experiments_md episodes/20261227_02 §2).

n1 (FACTOR_SWAP RING pattern) changes the scan pattern AND removes points. n1d is Pandar64 without the channels outside
nuScenes' vertical field of view (RING fov_cut), thinned at random to n1's points per range bin, as detection's h^eq row on
PandaSet-64 (RING_FOV_CUT, then sample_points_hist_based to the lattice row's own count):
    h_T - n1d = the cost of the lost points,   n1d - n1 = the scan-pattern cost at one density.

Choices, fixed before any count: range bins are a1's and b0d's (planar range about the sensor xy origin, 0..300 m, 200 bins
of 1.5 m, detection's bin width; min_fraction 0.01); points are counted over ALL azimuths, because the rows are scored over
all azimuths (the in-cone counts are reported beside); rate[b] = min(1, rho_n1(b) / rho_cut(b)).

Every cloud is made by pcseg.factor_ops.FactorOps from the configs' own RING blocks, the code the training rows run.
Phase 1 counts the recorded cloud, the cut and n1; phase 2 applies the written rate file and counts n1d. Occupied 0.05 m
voxels (the network's input) are counted beside the points and are not matched. The lidar files are read without their
labels (factor_ops.read_points). The rate file is never overwritten.

    python3 analysis/pcseg_ring_density_bins.py --out_dir /home/koyama/data/pcseg/factor_stats --workers 8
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
from analysis.pcseg_render_density_bins import BANDS, MIN_HIST_BIN_FRACTION, band_table, rate_record  # noqa: E402
from analysis.pcseg_render_density_bins import _map  # noqa: E402

DEVICE = 0
CFG_LAT = 'cfgs/pcseg/spunet-p1-n1-nuslat-xyz.yaml'
CFG_EQ = 'cfgs/pcseg/spunet-p1-n1d-nuslat-density-xyz.yaml'
OUT_PREFIX = 'p1_ring_density_bins'
CODE_FILES = ('tools/analysis/pcseg_ring_density_bins.py', 'pcseg/factor_ops.py', 'pcseg/grid_sample.py',
              'pcdet/datasets/pandaset/pandaset_rings.py')


def count(coord, shift, cone, grid, key, idx):
    """(points per range bin over all azimuths, in the cone, occupied voxels over all azimuths) of the points idx of one
    frame. `coord` is load()'s shifted cloud; each voxel is counted at its representative's range (evaluation's draw)."""
    from pcseg.factor_ops import cone_keep, planar_range, range_bins
    from pcseg.grid_sample import grid_sample
    from pcseg.pandaset_seg import key_seed
    c = coord[idx]
    b = range_bins(planar_range(c, shift), MAX_DIST, NUM_BINS)
    v, _, _ = grid_sample(c, grid, np.random.default_rng(key_seed(key)))
    return np.stack([np.bincount(b, minlength=NUM_BINS), np.bincount(b[cone_keep(c, shift, *cone)], minlength=NUM_BINS),
                     np.bincount(b[v], minlength=NUM_BINS)])


def sequence_counts(job):
    """Summed counts [3, NUM_BINS] and per-frame points of every variant in `specs` ({name: FACTOR_SWAP block or None})."""
    from pcseg.factor_ops import FactorOps, read_points
    from pcseg.pandaset_seg import N_FRAMES, frame_key, load_poses
    root, seq, shift, cone, grid, limit, specs = job
    ops = {k: None if s is None else FactorOps(s, DEVICE, shift) for k, s in specs.items()}
    poses = load_poses(root, seq)
    hist = {k: np.zeros((3, NUM_BINS), dtype=np.int64) for k in specs}
    rows = {k: [] for k in specs}
    for f in range(N_FRAMES if limit is None else min(limit, N_FRAMES)):
        pts, _ = read_points(root, seq, f, DEVICE, poses[f])
        coord, key = pts[:, :3] + shift, frame_key(seq, f)
        for k, op in ops.items():
            idx = np.arange(len(coord)) if op is None else op(coord, pts[:, 3], key)[0]
            h = count(coord, shift, cone, grid, key, idx)
            hist[k] += h
            rows[k].append(h.sum(1).tolist())
    return hist, rows


def gather(res):
    return ({k: sum(r[0][k] for r in res) for k in res[0][0]},
            {k: np.asarray([x for r in res for x in r[1][k]], dtype=np.int64) for k in res[0][1]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit_sequences', type=int, default=None, help='quick checks only')
    ap.add_argument('--limit_frames', type=int, default=None, help='quick checks only')
    a = ap.parse_args()
    os.chdir(TOOLS)
    import train_seg
    from pcseg.pandaset_seg import has_semseg
    lat, eq = train_seg.load_cfg(CFG_LAT), train_seg.load_cfg(CFG_EQ)
    d = lat.DATA
    if int(d.LIDAR_DEVICE) != DEVICE or int(eq.DATA.LIDAR_DEVICE) != DEVICE:
        raise ValueError('both configs must read Pandar64')
    shift = np.asarray(d.SHIFT_COOR, dtype=np.float32)
    cone = (float(lat.EVAL.CONE.FOV_DEG), float(lat.EVAL.CONE.get('HEADING_DEG', 0.0)))
    seqs = [s for s in d.SPLITS.train if has_semseg(d.ROOT, s)][:a.limit_sequences]
    if not a.limit_sequences and len(seqs) != int(d.EXPECT_SEQUENCES.train):
        raise ValueError('%d sequences, the config expects %d' % (len(seqs), int(d.EXPECT_SEQUENCES.train)))
    rate_path = os.path.join(a.out_dir, os.path.basename(eq.DATA.FACTOR_SWAP.DENSITY.RATES))
    if os.path.exists(rate_path):
        raise FileExistsError('%s exists; a rate file is never overwritten' % rate_path)
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()

    def run(specs):
        return gather(_map(sequence_counts, [(d.ROOT, s, shift, cone, float(d.GRID_SIZE), a.limit_frames, specs)
                                             for s in seqs], a.workers))

    cut = {'RING': dict(eq.DATA.FACTOR_SWAP.RING)}
    hist, rows = run({'raw': None, 'cut': cut, 'n1': {'RING': dict(d.FACTOR_SWAP.RING)}})
    frames = len(rows['raw'])
    rho = {k: h[0] / frames for k, h in hist.items()}
    rate, guarded = rate_record(rho['cut'], rho['n1'])
    prov = provenance({'sequences': seqs, 'split': 'train', 'frames': frames, 'cfg_n1': CFG_LAT, 'cfg_n1d': CFG_EQ,
                       'quick_check': bool(a.limit_sequences or a.limit_frames),
                       'labels_read': 'none (lidar files and the ring-label cache, which is a laser-channel index)'})
    prov['uncommitted'] = git('status', '--porcelain', '--', *CODE_FILES)
    prov['sha256'] = {f: sha256(os.path.join(REPO, f)) for f in CODE_FILES}
    with open(rate_path, 'w') as f:
        json.dump({'kind': 'pcseg_density_rate', 'arm': 'n1d', 'apply_to_device': DEVICE,
                   'apply_to_cloud': cut, 'reference_cloud': {'RING': dict(d.FACTOR_SWAP.RING)},
                   'max_dist': MAX_DIST, 'num_bins': NUM_BINS,
                   'bin_edges_m': np.linspace(0.0, MAX_DIST, NUM_BINS + 1).tolist(), 'rate': rate.tolist(),
                   'rho_apply_per_frame': rho['cut'].tolist(), 'rho_reference_per_frame': rho['n1'].tolist(),
                   'min_hist_bin_fraction': MIN_HIST_BIN_FRACTION, 'guarded_bins': guarded.tolist(),
                   'note': 'rate[b] = min(1, rho_reference / rho_apply); rho = points per frame per planar range bin over '
                           'all azimuths of the TRAIN split; applied AFTER RING fov_cut', 'provenance': prov}, f, indent=1)

    h2, r2 = run({'n1d': {**cut, 'DENSITY': {'RATES': rate_path}}})
    hist.update(h2), rows.update(r2)
    names = ('raw', 'cut', 'n1', 'n1d')
    per_frame = {k: hist[k][0] / frames for k in names}
    busy = np.setdiff1d(np.arange(NUM_BINS), guarded)
    busy = busy[hist['n1'][0][busy] >= 10000]
    dev = per_frame['n1d'][busy] / per_frame['n1'][busy] - 1.0
    tot = {v: {k: float(hist[k][i].sum()) / frames for k in names}
           for i, v in enumerate(('points', 'points_in_cone', 'voxels'))}
    summary = {'frames': frames, 'sequences': len(seqs), 'per_frame': tot,
               'over_raw': {v: {k: t[k] / t['raw'] for k in names} for v, t in tot.items()},
               'n1d_over_n1': {v: t['n1d'] / t['n1'] for v, t in tot.items()},
               'n1d_vs_n1_per_bin': {'bins_compared': int(len(busy)),
                                     'max_abs_relative_difference': float(np.abs(dev).max()) if len(busy) else None,
                                     'rule': 'unguarded bins with >= 10,000 n1 points in the split'},
               'rate': {'min': float(rate.min()), 'max': float(rate.max()), 'guarded_bins': int(len(guarded)),
                        'n1_points_per_frame_in_guarded_bins': float(per_frame['n1'][guarded].sum()),
                        'cut_points_per_frame_in_guarded_bins': float(per_frame['cut'][guarded].sum())},
               'bands_points': band_table(per_frame, BANDS),
               'bands_voxels': band_table({k: hist[k][2] / frames for k in names}, BANDS),
               'points_p5_p50_p95': {k: [float(np.percentile(rows[k][:, 0], q)) for q in (5, 50, 95)] for k in names},
               'rate_file': rate_path, 'rate_file_sha256': sha256(rate_path), 'seconds': time.time() - t0,
               'provenance': prov}
    out = os.path.join(a.out_dir, OUT_PREFIX)
    np.savez(out + '.npz', rate=rate, guarded_bins=guarded, frames=frames,
             **{'hist_' + k: v for k, v in hist.items()}, **{'rows_' + k: v for k, v in rows.items()})
    with open(out + '.json', 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'provenance'}, indent=1))


if __name__ == '__main__':
    main()
