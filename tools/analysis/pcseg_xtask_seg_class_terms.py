"""Per-class factor terms of the S3 segmentation rows on P1 (experiments_md episodes/20261212_03, step 1; the class-wise
side of the cross-task comparison with detection). ANALYSIS: target labels.

The terms and gaps are those of pcseg_s3_readings.py (20261116_01 §8.10), taken per class instead of over the declared
16: term_k(c) = IoU_ref(c) - IoU_arm(c), seed-paired, in points, with the same reference and the same val as the mIoU term
(a1 / a2 against the PandarGT oracle on PandarGT val, a3 / a4 against the Pandar64 oracle on Pandar64 val, b1 / v1
against b0 on PandarGT val); gap(c) the per-class gap of the direction. Nothing new is trained or scored: the summed cone
matrices that tools/test_seg.py wrote are read again.

    python3 analysis/pcseg_xtask_seg_class_terms.py --out <json>     # CPU, <worktree>/tools
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import pcseg_s3_readings as R  # noqa: E402

# term -> (arm, val, reference (None = the oracle of that val, else an arm), the gap of its direction)
TERMS = {'term_a1': ('a1', 'gt', None, 'gap_64_to_gt'),
         'term_a2': ('a2', 'gt', None, 'gap_64_to_gt'),
         'term_a3': ('a3', '64', None, 'gap_gt_to_64'),
         'term_a4': ('a4', '64', None, 'gap_gt_to_64'),
         'term_b1': ('b1', 'gt', 'b0', 'gap_64_to_gt'),
         'term_v1': ('v1', 'gt', 'b0', 'gap_64_to_gt')}
GAPS = {'gap_64_to_gt': (('gt', 'gt'), ('64', 'gt')), 'gap_gt_to_64': (('64', '64'), ('gt', '64'))}


def class_terms(ref, arm, names):
    """{class: [points per seed]} from two lists of per-seed matrices (None where a matrix is missing)."""
    out = {}
    for n in names:
        if n in R.DROPPED:
            continue
        out[n] = [None if a is None or r is None else 100.0 * (R.per_class(r, names)[n] - R.per_class(a, names)[n])
                  for r, a in zip(ref, arm)]
    return out


def mean_of(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if len(v) == len(values) and v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.chdir(os.path.dirname(HERE))
    names = R.class_names('cfgs/pcseg/spunet-pandaset64.yaml')
    if names != R.class_names('cfgs/pcseg/spunet-pandasetgt.yaml'):
        raise ValueError('the two sensors map to different class orders')

    def mat(d):
        t = R.load_test_seg(d)
        return None if t is None else t['cone']

    cross = {(s, m, v): mat(R.cross_dir(s, m, v)) for s in R.SEEDS for m in ('64', 'gt') for v in ('64', 'gt')}
    res = {'names': names, 'dropped': list(R.DROPPED), 'seeds': list(R.SEEDS), 'gaps': {}, 'terms': {}, 'missing': []}
    for g, (hi, lo) in GAPS.items():
        res['gaps'][g] = class_terms([cross[(s,) + hi] for s in R.SEEDS], [cross[(s,) + lo] for s in R.SEEDS], names)
    for k, (arm, v, ref, gap) in TERMS.items():
        a = [mat(R.arm_dir(arm, s, R.VAL[v])) for s in R.SEEDS]
        r = ([cross[(s, v, v)] for s in R.SEEDS] if ref is None else [mat(R.arm_dir(ref, s, R.VAL[v])) for s in R.SEEDS])
        if any(x is None for x in a + r):
            res['missing'].append(k)
        per = class_terms(r, a, names)
        for i in range(len(R.SEEDS)):         # the class terms average to the declared mIoU term, seed by seed
            if a[i] is not None and r[i] is not None:
                m = 100.0 * (R.cone16(r[i], names) - R.cone16(a[i], names))
                if abs(np.mean([per[n][i] for n in per]) - m) > 1e-9:
                    raise RuntimeError('%s seed %d: the class terms do not average to the mIoU term' % (k, R.SEEDS[i]))
        res['terms'][k] = {n: {'values': per[n], 'mean': mean_of(per[n]), 'summary': R.summary(per[n]),
                               'gap': mean_of(res['gaps'][gap][n]),
                               'share': (None if mean_of(per[n]) is None or not mean_of(res['gaps'][gap][n]) else
                                         mean_of(per[n]) / mean_of(res['gaps'][gap][n]))} for n in per}
        res['terms'][k]['_of'] = gap
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    show = ('car', 'pedestrian', 'bicycle', 'motorcycle', 'truck', 'road', 'vegetation', 'manmade')
    print('missing: %s' % res['missing'])
    for g in GAPS:
        print('%s  %s' % (g, '  '.join('%s %.2f' % (n, mean_of(res['gaps'][g][n]) or float('nan')) for n in show)))
    for k, t in res['terms'].items():
        print('%s (%s)' % (k, t['_of']))
        for n in show:
            x = t[n]
            if x['mean'] is None:
                print('  %-11s incomplete' % n)
                continue
            print('  %-11s %6.2f [%s]  readable %s  gap %6.2f  share %s'
                  % (n, x['mean'], ', '.join('%.2f' % v for v in x['values']), x['summary'].get('readable'),
                     x['gap'], 'n.d.' if x['share'] is None else '%.2f' % x['share']))


if __name__ == '__main__':
    main()
