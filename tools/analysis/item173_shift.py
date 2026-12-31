"""Item 173 (experiments_md 20261003_05 §5 item 173): does the recipe's height shift explain why our N->K start places cars too high?

DTS's released recipe shifts nuScenes by 1.8 m and KITTI by 1.6 m. By the TRAIN clouds' ground (ground_height_offset.py, rule G) KITTI
needs 1.756 m. Both starts saw nuScenes alone, so KITTI's shift acts only at evaluation: they are rescored at 1.756 (scripts/
_item173_shift_eval.sh) and the height error of their boxes is measured as in item173_errors.py. ANALYSIS: KITTI val labels are read.

    python3 analysis/item173_shift.py gt|score OUT [--workers N]
    python3 analysis/item173_shift.py read OUT

Test: tests/test_item173_shift.py.
"""
import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
for _p in (TOOLS, TOOLS / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import item173_errors as e173  # noqa: E402
m176 = e173.m176

PAIR = 'N2K_SHIFT'
RECIPE, RULE_G = 1.6, 1.756
_CFG = str(TOOLS.parent / 'output/da-ieee-access/item173/centerpoint-car-dtsrecipe-%s-nuscenes2kitti/20261231_i173shift/eval/epoch_50/val/%s/result.pkl')
_OLD = m176.PAIRS[e173.PAIR]['rows']
ROWS = {
    'our_start_1.600': _OLD['our_start'],
    'our_start_1.600b': (None, _CFG % ('accum-start', 'our_1600'), None, None),        # the same checkpoint through this evaluation path
    'our_start_1.756': (None, _CFG % ('accum-start', 'our_1756'), None, None),
    'dts_start_1.600': _OLD['dts_start'],
    'dts_start_1.756': (None, _CFG % ('dts-start-int255', 'dts_1756'), None, None)}
m176.PAIRS[PAIR] = dict(target='kitti', cfg=None, labels=None, rows=ROWS)          # module level: the spawned workers need it
m176.ROWS[:] = list(ROWS)


def absolute_share(dz_recipe, dz_rule):
    """Share of the shift that the boxes do not follow: 1 = the detector learned an absolute height, 0 = a height relative to the points."""
    return (dz_recipe - dz_rule) / (RULE_G - RECIPE)


def verdict(dz_recipe, dz_rule):
    return 'EXPLAINS' if abs(dz_rule) < abs(dz_recipe) / 2 else 'does not explain'


def read(out):
    S = {s['row']: s for s in json.load(open(Path(out) / ('%s_scores.json' % PAIR)))}
    print('Car, moderate, KITTI val, epoch 50, seed 666\n  row                 BEV /    3D | 3D, height corrected | median dz (m) | size ratio l w h | recall 0.7 BEV')
    for r, s in S.items():
        a, m = s['ap'], s['residuals']['metric']
        print('  %-17s %6.2f / %6.2f | %6.2f | %+.3f | %.3f %.3f %.3f | %.3f' % (
            r, a['none']['bev07'], a['none']['3d07'], a['z']['3d07'], m['dz'], *m['size_ratio'], m['recall07']))
    dz = {r: s['residuals']['metric']['dz'] for r, s in S.items()}
    for w in ('our', 'dts'):
        old, new = dz[w + '_start_1.600'], dz[w + '_start_1.756']
        print('%s: dz %+.3f -> %+.3f, share of the shift not followed %.2f' % (w, old, new, absolute_share(old, new))
              + (', reading: the shift %s' % verdict(old, new) if w == 'our' else ''))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['gt', 'score', 'read']); p.add_argument('out'); p.add_argument('--workers', type=int, default=5)
    a = p.parse_args(); a.pair = PAIR
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {'gt': m176.cmd_gt, 'score': m176.cmd_score, 'read': lambda a: read(a.out)}[a.step](a)


if __name__ == '__main__':
    main()
