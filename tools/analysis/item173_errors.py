"""Item 173 (experiments_md 20261003_05 §5 item 173): which part of the boxes makes our N->K student score lower than DTS's in 3D
while both are level in BEV? Both trained with DTS's released recipe. ANALYSIS: KITTI val labels are read to explain a result.

    python3 analysis/item173_errors.py gt|score OUT [--workers N]   # item 176's steps on this item's six detectors
    python3 analysis/item173_errors.py read OUT                      # the table and the reading fixed in the report

Item 176's corrections (`box`, `size`, `centre`, `yaw`, `fp`, `miss`) plus `z` (height of the centre alone), `zh` (height of the
centre and of the box) and `lwxy` (everything else of size and centre). Test: tests/test_item173_errors.py.
"""
import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
for _p in (TOOLS, TOOLS / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import item176_pl_errors as m176  # noqa: E402

PAIR = 'N2K_DTSRECIPE'
R = m176.RUNS
# at module level, so that the spawned workers of item 176's pool see it too
m176.PAIRS[PAIR] = dict(target='kitti', cfg=None, labels=None, rows={
    'dts_start': (44931, R % ('20261229_232702-5ns7vibv', 50), 68.9333, 44.0986),
    'dts_666': (44932, R % ('20261230_054529-v1gcc3r2', 10), 81.3083, 60.1100),
    'dts_667': (44933, R % ('20261230_061913-hp5qzcop', 10), 81.2215, 62.2132),
    'our_start': (44934, R % ('20261230_044344-jt0mf0ul', 50), 80.5579, 42.5594),
    'our_666': (44936, R % ('20261231_073810-al1xz3yo', 10), 82.9854, 45.5634),
    'our_667': (44937, R % ('20261231_090800-6nw0s3ih', 10), 82.9229, 45.5616)})
m176.ROWS[:] = list(m176.PAIRS[PAIR]['rows'])
m176.PARTS.update(z=[2], zh=[2, 5], lwxy=[0, 1, 3, 4])
m176.FIXES[:] = ['box', 'size', 'centre', 'yaw', 'fp', 'miss', 'z', 'zh', 'lwxy']


def explains(gap, gap_fixed):
    """The part explains the gap when correcting it in both detectors leaves less than half of it at every seed."""
    return all(abs(f) < abs(g) / 2 for g, f in zip(gap, gap_fixed))


def read(out):
    S = {s['row']: s for s in json.load(open(Path(out) / ('%s_scores.json' % PAIR)))}
    print('Car, moderate, KITTI val: this evaluation minus the logged value (BEV / 3D)')
    for r, s in S.items():
        a = s['ap']['none']
        print('  %-10s %6.2f / %6.2f | %+.3f / %+.3f' % (r, a['bev07'], a['3d07'], a['bev07'] - s['logged'][0], a['3d07'] - s['logged'][1]))
    print('\n3D AP after a correction of the boxes with the labels')
    names = ['none'] + m176.FIXES
    print('  %-10s ' % 'row' + ' '.join('%7s' % n for n in names))
    for r, s in S.items():
        print('  %-10s ' % r + ' '.join('%7.2f' % s['ap'][n]['3d07'] for n in names))
    print('\nours - DTS in 3D (seed 666, 667) and the reading')
    gap = {n: [S['our_%d' % k]['ap'][n]['3d07'] - S['dts_%d' % k]['ap'][n]['3d07'] for k in (666, 667)] for n in names}
    for n in names:
        print('  %-7s %+6.2f %+6.2f %s' % (n, *gap[n], '' if n == 'none' else 'EXPLAINS' if explains(gap['none'], gap[n]) else ''))
    print('\nmedian residuals of the counted cars with a detection at BEV IoU >= 0.3')
    for r, s in S.items():
        m = s['residuals']['metric']
        print('  %-10s dz %+.3f m | size ratio l w h %.3f %.3f %.3f | |lon| |lat| |z| %.3f %.3f %.3f | recall 0.7 BEV %.3f' % (
            r, m['dz'], *m['size_ratio'], *m['abs_lon_lat_z'], m['recall07']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['gt', 'score', 'read']); p.add_argument('out'); p.add_argument('--workers', type=int, default=6)
    a = p.parse_args(); a.pair = PAIR
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {'gt': m176.cmd_gt, 'score': m176.cmd_score, 'read': lambda a: read(a.out)}[a.step](a)


if __name__ == '__main__':
    main()
