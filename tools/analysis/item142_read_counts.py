"""experiments_md 20261003_05 §5 item 142, part A reader (design fixed in T05 a5b738d, 2026-12-21 08:45 JST, before any
number). CPU, label-free counts; no AP.

Reads, per pair, two outputs of `analysis/arm_point_count_bins.py measure` in <dir>: <pair>-L.json (the lattice row as
trained) and <pair>-LD.json (the lattice row plus the per-bin drop to the target's in-grid count). `points` = points inside
the voxel grid, z included; ratios per 5-m bin of horizontal range, 0-70 m (14 bins), against the target measured in the
same file (nuScenes TRAIN, eval-mode view).

Checks and readings, as declared:
  c2    W->N and P_s->N: L / T per frame, 0-70 m, within +-0.03 of item 28's 0.6431 / 0.6788 (31486 / 31488 JSONs).
  R-A1  excess bins (L / T > 1.10) and deficit bins (L / T < 0.90), each with its share of the target's 0-70 m points.
  R-A2  D "matches the excess" on a pair if every excess bin reads (L+D) / T within [0.90, 1.10].
  R-A3  deficit share >= 10 % -> an accumulate-before-lattice operator is designed for the pair and brought to the user;
        below 10 % it is not built.
  Beside: occupied voxels per bin (ratios), Car boxes per frame, the share of Car boxes under 5 points.

    python analysis/item142_read_counts.py <dir>        # writes <dir>/read_counts.txt and read_counts.json; exit 1 if
                                                        # a file is missing or c2 fails
"""
import json
import os
import sys

import numpy as np

PAIRS = [('w2n', 'W->N'), ('p2n', 'P_s->N'), ('l40', 'L_40->N'), ('l64', 'L_64->N')]
K = 14                                   # 5-m bins 0-70 m
C2 = {'w2n': 0.6431, 'p2n': 0.6788}      # item 28 (2026-11-03), lattice / target per frame, `points`, 0-70 m
C2_TOL = 0.03
HI, LO = 1.10, 0.90
DEFICIT_SHARE = 0.10


def mean(d, side, unit='points'):
    return np.asarray(d[side][unit]['mean'][:K], dtype=np.float64)


def ratio(a, b):
    return np.where(b > 0, a / np.maximum(b, 1e-12), np.nan)


def read_pair(dirname, key):
    files = {v: os.path.join(dirname, '%s-%s.json' % (key, v)) for v in ('L', 'LD')}
    missing = [f for f in files.values() if not os.path.exists(f)]
    if missing:
        return None, missing
    L, LD = (json.load(open(files[v])) for v in ('L', 'LD'))
    t, t2 = mean(L, 'target'), mean(LD, 'target')
    l, ld = mean(L, 'source'), mean(LD, 'source')
    rl, rld = ratio(l, t), ratio(ld, t)
    share = t / t.sum()
    excess = [i for i in range(K) if rl[i] > HI]
    deficit = [i for i in range(K) if rl[i] < LO]
    out = dict(
        cfg_L=L['cfg'], cfg_LD=LD['cfg'], calibrated_LD=LD.get('calibrated'), in_grid_LD=LD.get('in_grid'),
        target_split=L['target_split'], frames=L['source']['points']['frames'],
        target_files_max_rel_diff=float(np.nanmax(np.abs(ratio(t2, t) - 1.0))),
        L_over_T=rl.tolist(), LD_over_T=rld.tolist(), target_share=share.tolist(),
        per_frame=dict(L_over_T=float(l.sum() / t.sum()), LD_over_T=float(ld.sum() / t.sum()),
                       T=float(t.sum()), L=float(l.sum()), LD=float(ld.sum())),
        excess_bins=excess, deficit_bins=deficit,
        excess_share=float(share[excess].sum()), deficit_share=float(share[deficit].sum()),
        voxels=dict(L_over_T=ratio(mean(L, 'source', 'voxels'), mean(L, 'target', 'voxels')).tolist(),
                    LD_over_T=ratio(mean(LD, 'source', 'voxels'), mean(LD, 'target', 'voxels')).tolist()),
        car_boxes_per_frame=dict(L=L['source'].get('boxes_per_frame', {}).get('Car'),
                                 LD=LD['source'].get('boxes_per_frame', {}).get('Car')),
        car_boxes_under_5=dict(L=L['source'].get('car_boxes_under_5_points_share'),
                               LD=LD['source'].get('car_boxes_under_5_points_share')),
    )
    out['R_A2_matches_excess'] = bool(excess) and all(LO <= rld[i] <= HI for i in excess)
    out['R_A2_excess_bins_LD'] = {int(i): float(rld[i]) for i in excess}
    out['R_A3_build_fill'] = out['deficit_share'] >= DEFICIT_SHARE
    if key in C2:
        out['c2'] = dict(ref=C2[key], got=out['per_frame']['L_over_T'],
                         ok=abs(out['per_frame']['L_over_T'] - C2[key]) <= C2_TOL)
    return out, []


def fmt(v):
    return ' '.join('%5.2f' % x for x in v)


def main(dirname):
    res, lines, bad = {}, [], 0
    lines.append('item 142 part A: points inside the voxel grid per 5-m bin, 0-70 m, source / target (nuScenes TRAIN)')
    lines.append('bins (m):        ' + ' '.join('%5d' % (5 * i) for i in range(K)))
    for key, label in PAIRS:
        r, missing = read_pair(dirname, key)
        if r is None:
            lines.append('%s: MISSING %s' % (label, missing))
            bad += 1
            continue
        res[key] = r
        lines.append('')
        lines.append('%s (L %s; L+D %s; %d frames per side; target files differ by at most %.4f)'
                     % (label, r['cfg_L'], r['cfg_LD'], r['frames'], r['target_files_max_rel_diff']))
        lines.append('  target share:  ' + fmt(r['target_share']))
        lines.append('  L / T:         ' + fmt(r['L_over_T']))
        lines.append('  (L+D) / T:     ' + fmt(r['LD_over_T']))
        lines.append('  voxels L / T:  ' + fmt(r['voxels']['L_over_T']))
        lines.append('  voxels LD / T: ' + fmt(r['voxels']['LD_over_T']))
        pf = r['per_frame']
        lines.append('  per frame 0-70 m: T %.0f, L %.0f (%.3f), L+D %.0f (%.3f)'
                     % (pf['T'], pf['L'], pf['L_over_T'], pf['LD'], pf['LD_over_T']))
        if 'c2' in r:
            lines.append('  c2: L / T per frame %.4f against %.4f +- %.2f: %s'
                         % (r['c2']['got'], r['c2']['ref'], C2_TOL, 'PASS' if r['c2']['ok'] else 'FAIL'))
            bad += 0 if r['c2']['ok'] else 1
        lines.append('  R-A1: excess bins %s (share %.3f), deficit bins %s (share %.3f)'
                     % ([5 * i for i in r['excess_bins']], r['excess_share'], [5 * i for i in r['deficit_bins']],
                        r['deficit_share']))
        lines.append('  R-A2: D %s (excess bins after D: %s)'
                     % ('matches the excess' if r['R_A2_matches_excess'] else 'does NOT match the excess',
                        {5 * k: round(v, 3) for k, v in r['R_A2_excess_bins_LD'].items()}))
        lines.append('  R-A3: deficit share %.3f %s 0.10 -> %s'
                     % (r['deficit_share'], '>=' if r['R_A3_build_fill'] else '<',
                        'design the accumulate-before-lattice operator, bring it to the user' if r['R_A3_build_fill']
                        else 'not built'))
        lines.append('  beside: Car boxes per frame L %s, L+D %s; Car boxes under 5 points L %s, L+D %s'
                     % (r['car_boxes_per_frame']['L'], r['car_boxes_per_frame']['LD'], r['car_boxes_under_5']['L'],
                        r['car_boxes_under_5']['LD']))
    lines.append('')
    lines.append('problems: %d' % bad)
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(dirname, 'read_counts.txt'), 'w') as f:
        f.write(text + '\n')
    with open(os.path.join(dirname, 'read_counts.json'), 'w') as f:
        json.dump(res, f, indent=1)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
