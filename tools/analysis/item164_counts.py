"""Item 164 (experiments_md T05 §5 item 164): IA-SSD's Lyft-64 P (scan pattern) and L (random, equal density) before a launch.
CPU, from ST3D/tools inside the container:   python3 analysis/item164_counts.py [--frames 300] [--out JSON]

1. Counts: points inside the voxel grid that ENTER the fixed budget step, per 5-m range bin, over strided TRAIN frames in
   training mode, L with its calibration installed as train.py does. L / P must lie in 0.8-1.25 in every bin of 0-70 m and in
   0.9-1.1 per frame (arm_point_count_bins.py's bands). That tool itself needs voxels, which IA-SSD does not build.
2. Calibration: L's source and reference points per frame, rate range and corrected bins against what CenterPoint's L logged
   (39937, item 121), with item98_lyft_calibration_check.py's tolerances.
Exit 1 on any failure. Tests: tests/test_item164_counts.py.
"""
import argparse
import json
import logging
import os
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
D = 'cfgs/da-ieee-access-analysis/item164/'
P, L = D + 'iassd-x4-ringpattern-pb-lyft64.yaml', D + 'iassd-x4-latcount-pb-lyft64.yaml'
CELL = dict(cfg=L, block='DATA_CONFIG', job=39937, src=100132, ref=16328, rate=(0.08, 0.51), below=50)
FRAME_BAND, BIN_BAND, N_BINS = (0.9, 1.1), (0.8, 1.25), 14     # 0-70 m in 5-m bins


def verdict(p, l):
    """(problems, per-bin L / P, per-frame L / P) from the mean counts per 5-m bin of P and L."""
    p, l = np.asarray(p, float)[:N_BINS], np.asarray(l, float)[:N_BINS]
    ratio = l / np.maximum(p, 1e-9)
    frame = float(l.sum() / max(p.sum(), 1e-9))
    bad = ['bin %d-%d m: L / P %.3f' % (5 * i, 5 * i + 5, r) for i, r in enumerate(ratio)
           if not BIN_BAND[0] <= r <= BIN_BAND[1]]
    if not FRAME_BAND[0] <= frame <= FRAME_BAND[1]:
        bad.append('per frame: L / P %.3f' % frame)
    return bad, ratio, frame


def measure(cfg_file, frames, logger):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    import iassd_pb_budget_census as C
    from arm_point_count_bins import bin_counts, in_voxel_range
    cfg = cfg_from_yaml_file(cfg_file, EasyDict())
    np.random.seed(666)
    ds, blk, how = C.build_block(cfg, 'DATA_CONFIG', 'train', logger)
    rec, _, _, before = C._hook(ds)
    rows = []
    for i in C.strided_indices(len(ds), frames):
        rec.clear()
        ds[i]
        rows.append(bin_counts(in_voxel_range(rec['xyz'], blk.POINT_CLOUD_RANGE)[:, :2]))
    print('%s\n  %s; processors before the budget %s; %d frames' % (cfg_file, how, before, len(rows)), flush=True)
    return np.mean(rows, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=300)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    os.chdir(TOOLS)
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    import item98_lyft_calibration_check as cal
    logger = logging.getLogger('item164'); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    p, l = measure(P, a.frames, logger), measure(L, a.frames, logger)
    bad, ratio, frame = verdict(p, l)
    print('bin (m)  P  L  L / P')
    for i in range(N_BINS):
        print('%2d-%2d  %.0f  %.0f  %.3f' % (5 * i, 5 * i + 5, p[i], l[i], ratio[i]))
    print('0-70 m per frame  %.0f  %.0f  %.3f' % (p[:N_BINS].sum(), l[:N_BINS].sum(), frame))
    got = cal.on_the_fly(cfg_from_yaml_file(L, EasyDict()), CELL, 1000, logger)
    for ok, msg in cal.compare(got, CELL):
        print('    [%s] calibration: %s' % ('ok' if ok else 'FAIL', msg))
        if not ok:
            bad.append(msg)
    if a.out:
        json.dump(dict(p=list(map(float, p)), l=list(map(float, l)), ratio=list(map(float, ratio)), frame=frame,
                       calibration=got, problems=bad), open(a.out, 'w'))
    print('FAIL: ' + '; '.join(bad) if bad else 'MATCHED: every bin and the frame inside the bands, calibration as CenterPoint\'s L')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
