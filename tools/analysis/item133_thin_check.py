"""Procedure check 1 of experiments_md 20261003_05 §5 item 133 M (design fixed 2026-12-18 13:10 JST, before any number): before any
GPU row runs, show on real frames that h^eq's training cut acts on BOTH loaders adabn_eval.py builds from an M twin (the val
loader and the AdaBN statistics loader: TRAIN split, eval-mode view), that every row of a target sees the same clouds, and that
S'' TRAIN carries about as many points as h^eq trained on.

Per part (K KITTI, W Waymo, P PandaSet-64), on N frames of each loader (the statistics loader's own strided frames, subsampled;
val frames at a fixed stride), points per frame after the data processor (what the network sees), against the unthinned target
oracle's config on the SAME frames (item47_thin_check.loaders):
  - thinned < reference on every frame, and mean(thinned) / mean(reference) < 0.5, on both loaders;
  - every twin of the part gives the same count per frame (frame-seeded draws);
  - the mean in-grid points per frame (inside POINT_CLOUD_RANGE, z included, horizontal range < 75 m; arm_point_count_bins'
    count) of S'' TRAIN within 10 % of the h^eq row's count-gate value (/home/koyama/data/arm_point_counts, as trained with
    augmentation on, so not exact).
Exit 1 if any check fails. CPU only, run as a Slurm CPU job (never on the master):

    python3 analysis/item133_thin_check.py --part K --frames 20 --out /home/koyama/data/item133/M/thin_check_K.json

--fe (part K only): the same checks on item 133 FE's (d) twins (F's cropped configs + M's KITTI cut; T05 item 133 FE, design
fixed 2026-12-19 14:55 JST), against F's cropped O config and F's L gate (FE_GATE, job 40942).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))

GATE = {'K': '/home/koyama/data/arm_point_counts/k-latcount.json',
        'W': '/home/koyama/data/arm_point_counts/w2n-latcount.json',
        'P': '/home/koyama/data/arm_point_counts/p2n-latcount.json'}
FE_GATE = '/home/koyama/data/item133/F/k-fov-latcount.json'   # F's L (cropped), arm_point_count_bins, job 40942
GATE_BAND = 0.10
THIN_MAX = 0.5


def gate_points(path):
    r = json.load(open(path))
    return float(sum(r['source']['points']['mean']))


def in_grid(ds, d):
    import arm_point_count_bins as apc
    return int(apc.bin_counts(apc.in_voxel_range(d['points'], ds.point_cloud_range)[:, :2]).sum())


def checks(ref, got, ingrid_mean, gate):
    """The design's three checks on counts already taken; returns (per-split rows, failures)."""
    rows, failures = {}, []
    for split in ('stats', 'val'):
        ratio = sum(got[split]) / max(1, sum(ref[split]))
        fewer = all(g < r for g, r in zip(got[split], ref[split]))
        rows[split] = dict(counts=got[split], ratio=ratio, fewer_on_every_frame=fewer)
        if not (fewer and ratio < THIN_MAX):
            failures.append('%s: ratio %.3f, fewer on every frame %s' % (split, ratio, fewer))
    rel = ingrid_mean / gate - 1.0
    rows['gate'] = dict(ingrid_mean=ingrid_mean, gate=gate, rel=rel)
    if abs(rel) > GATE_BAND:
        failures.append('S\'\' TRAIN in-grid %.0f against the gate %.0f (%+.1f %%)' % (ingrid_mean, gate, 100 * rel))
    return rows, failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--part', choices=['K', 'W', 'P'], required=True)
    p.add_argument('--frames', type=int, default=20)
    p.add_argument('--out', required=True)
    p.add_argument('--fe', action='store_true', help="item 133 FE's (d) twins on F's cropped configs (part K only)")
    args = p.parse_args()
    import _init_path  # noqa: F401
    import item47_thin_check as t47
    import make_item133_configs as m133
    from pcdet.utils import common_utils
    os.chdir(TOOLS)
    logger = common_utils.create_logger(rank=0)
    if args.fe:
        assert args.part == 'K', '--fe is KITTI only'
        cfgs = sorted({m133.fe_twin_path('M', row) for row in m133.F_ROWS})
        oracle, gate_file = m133.f_cfg_path('O'), FE_GATE
    else:
        cfgs = sorted({r[6] for r in m133.M_ROWS if r[0] == args.part})
        oracle, gate_file = t47.ORACLE[args.part], GATE[args.part]
    for c in cfgs:
        assert (TOOLS / c).exists(), 'twin not written yet: %s' % c
    res = {'part': args.part, 'fe': args.fe, 'frames': args.frames, 'configs': {}, 'failures': []}
    s_ds, s_idx, v_ds = t47.loaders(oracle, logger)
    s_pick, v_pick = t47.pick(s_idx, args.frames), t47.pick(list(range(len(v_ds))), args.frames)
    ref = {'stats': t47.counts(s_ds, s_pick), 'val': t47.counts(v_ds, v_pick)}
    res['reference'] = dict(cfg=oracle, stats_frames=s_pick, val_frames=v_pick, **ref)
    gate = gate_points(gate_file)
    for c in cfgs:
        s_ds, s_idx2, v_ds = t47.loaders(c, logger)
        if s_idx2 != s_idx:
            res['failures'].append('%s: statistics frames differ from the reference' % c)
        got, ingrid = {'stats': [], 'val': t47.counts(v_ds, v_pick)}, []
        for i in s_pick:
            d = s_ds[i]
            got['stats'].append(int(d['points'].shape[0]))
            ingrid.append(in_grid(s_ds, d))
        rows, failures = checks(ref, got, float(np.mean(ingrid)), gate)
        res['configs'][c] = rows
        res['failures'] += ['%s %s' % (c, f) for f in failures]
        print('%-90s stats %.3f val %.3f in-grid %.0f gate %.0f (%+.1f %%)'
              % (c, rows['stats']['ratio'], rows['val']['ratio'], rows['gate']['ingrid_mean'], gate,
                 100 * rows['gate']['rel']), flush=True)
    first = res['configs'][cfgs[0]]
    for c in cfgs[1:]:
        for split in ('stats', 'val'):
            if res['configs'][c][split]['counts'] != first[split]['counts']:
                res['failures'].append('%s %s: counts differ from %s' % (c, split, cfgs[0]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print('failures: %d %s' % (len(res['failures']), res['failures']))
    print('wrote', args.out)
    sys.exit(1 if res['failures'] else 0)


if __name__ == '__main__':
    main()
