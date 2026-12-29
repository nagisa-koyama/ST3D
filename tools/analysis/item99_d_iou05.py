"""Item 99 (d) at IoU 0.5 beside IoU 0.7 (experiments_md 20261003_05 §5 items 46, 49b, 99): claim (iii)'s residual table
(tab:gslmain; item 46 with 49b's N->K seed 667) and tab:iassd. ANALYSIS: target labels score only; nothing is selected.
Host python, logs only (the evaluation jobs' own error logs, 4 decimals).

    python3 analysis/item99_d_iou05.py

tab:gslmain. Components (Car BEV AP_R40; KITTI moderate, nuScenes / Waymo the KITTI metric's all-object column), item 46's definitions:
O = T_src - T, G = E_src - T_src, S = E - E_src, L = PL - E; O + G + S + L = PL - T. Reading, as item 46: two seeds, mean
>= 2 with one sign at both seeds = present, else level. Gate: every arm's IoU 0.7 value equals the value on record (T05
item 46 / 49b) within 0.005, or nothing is read.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iou05_audit as A  # noqa: E402

# (job, block index) per arm; block 0 = `none`, block 1 = `src` (item 46's eval script order), with the value on record
ARMS = {
    'L->N': dict(col=0, T=((33106, 0), 23.17), T_src=((33106, 1), 22.93),
                 s666=dict(E=((33103, 0), 30.52), E_src=((33103, 1), 24.73), PL=((33112, 0), 33.39)),
                 # E2 `none` from the node05 recheck 33305 (33225 ran it on a Turing node, 0.14 off), as item 46
                 s667=dict(E=((33305, 0), 30.47), E_src=((33225, 1), 23.94), PL=((33226, 0), 33.22))),
    'N->K': dict(col=1, T=((33107, 0), 73.71), T_src=((33107, 1), 73.10),
                 s666=dict(E=((33104, 0), 76.40), E_src=((33104, 1), 76.50), PL=((33110, 0), 76.66)),
                 s667=dict(E=((35155, 0), 75.53), E_src=((35155, 1), 75.52), PL=((34830, 0), 76.63))),
    'N->W': dict(col=0, T=((33108, 0), 51.58), T_src=((33108, 1), 51.59),
                 s666=dict(E=((33105, 0), 53.14), E_src=((33105, 1), 53.52), PL=((33111, 0), 55.66)),
                 s667=dict(E=((33265, 0), 53.45), E_src=((33265, 1), 53.69), PL=((33266, 0), 55.71))),
}
KEYS = {'bev_0.7': ('c07', 0), 'bev_0.5': ('c05', 0), '3d_0.7': ('c07', 1), '3d_0.5': ('c05', 1)}

# tab:iassd (20261024_03 / _05, 20261025_01): each arm = the mean of its two scorings (job, block; -1 = last block). KITTI
# rows (N->K) are scored under the camera-FOV crop, moderate column; the teacher of both pseudo-label seeds is PB A1 seed
# 666. Values on record (IoU 0.7 BEV contrast) gate the read.
IASSD = [
    ('W->N lattice - target-density, point budget (1 seed)', 0,
     [((30413, -1), (30414, -1))], [((30415, -1), (30416, -1))], [4.98]),
    ('W->N lattice - target-density, 16,384 points (2 seeds)', 0,
     [((27926, -1), (27967, -1)), ((30365, -1), (30367, -1))],
     [((27968, -1), (28020, 0)), ((30366, -1), (30368, -1))], [3.56, 3.52]),
    ('P_s->N lattice - target-density, point budget (1 seed)', 0,
     [((30445, -1), (30446, -1))], [((30447, -1), (30448, -1))], [4.55]),
    ('N->K accumulation (A2) - single sweep (A1), crop (2 seeds)', 1,
     [((30428, 0), (30428, 1)), ((30516, 0), (30516, 1))], [((30423, 0), (30423, 1)), ((30492, 0), (30492, 1))],
     [-1.74, -2.45]),
    ('N->K pseudo-labels - teacher (A1 seed 666), crop (2 seeds)', 1,
     [((30518, 0), (30518, 1)), ((30541, 0), (30541, 1))], [((30423, 0), (30423, 1)), ((30423, 0), (30423, 1))],
     [2.17, 0.11]),
]


def components(t, t_src, e, e_src, pl):
    return {'O': t_src - t, 'G': e_src - t_src, 'S': e - e_src, 'L': pl - e, 'PL - T': pl - t}


def reading(a, b):
    m = (a + b) / 2
    return 'present' if abs(m) >= 2 and (a > 0) == (b > 0) == (m > 0) else 'level'


def main():
    cache, problems, out = {}, [], []

    def val(arm, col, x):
        (job, i), rec = arm
        if job not in cache:
            cache[job] = A.read_job(job)[0] or []
        blk = cache[job][i]
        v07 = blk['c07'][0][col]
        if abs(v07 - rec) > 0.005:
            problems.append('%s block %d: IoU 0.7 %.4f vs %.2f on record' % (job, i, v07, rec))
        key, k = KEYS[x]
        return blk[key][k][col]

    for pair, a in ARMS.items():
        per = {}
        for s in ('s666', 's667'):
            per[s] = {x: components(val(a['T'], a['col'], x), val(a['T_src'], a['col'], x), val(a[s]['E'], a['col'], x),
                                    val(a[s]['E_src'], a['col'], x), val(a[s]['PL'], a['col'], x)) for x in KEYS}
        out.append('%s' % pair)
        for c in ('PL - T', 'O', 'G', 'S', 'L'):
            row = []
            for x in ('bev_0.7', 'bev_0.5', '3d_0.7', '3d_0.5'):
                v6, v7 = per['s666'][x][c], per['s667'][x][c]
                row.append('%s %+.2f (%+.2f / %+.2f)%s' % (x, (v6 + v7) / 2, v6, v7,
                                                         '' if c in ('PL - T', 'O') else ' ' + reading(v6, v7)))
            out.append('  %-6s ' % c + ' | '.join(row))
    out.append('')
    out.append('tab:iassd (IA-SSD), contrast per seed, BEV / 3D at IoU 0.7 and 0.5')

    def arm(pair, col, x):
        key, k = KEYS[x]
        v = []
        for job, i in pair:
            if job not in cache:
                cache[job] = A.read_job(job)[0] or []
            v.append(cache[job][i][key][k][col])
        return sum(v) / len(v)

    for label, col, runs, ctrls, rec in IASSD:
        if '--absolute' in sys.argv:
            # The arms themselves (the manuscript session's request, 2026-12-05 22:10: tab:iassd printing control and run
            # APs): BEV / 3D at IoU 0.7 and 0.5, each arm the mean of its two scorings, per seed.
            for name, arms in (('run', runs), ('control', ctrls)):
                out.append('  %s / %s: %s' % (label, name, ' ; '.join(
                    'seed %d: %s' % (s + 1, ' '.join('%s %.2f' % (x, arm(p, col, x)) for x in KEYS))
                    for s, p in enumerate(arms))))
        d = {x: [arm(r, col, x) - arm(c, col, x) for r, c in zip(runs, ctrls)] for x in KEYS}
        for got, want in zip(d['bev_0.7'], rec):
            if abs(got - want) > 0.011:
                problems.append('%s: IoU 0.7 BEV %.3f vs %.2f on record' % (label, got, want))
        out.append('  %s' % label)
        out.append('    ' + ' | '.join('%s %+.2f (%s)' % (x, sum(v) / len(v), ' / '.join('%+.2f' % y for y in v))
                                     for x, v in d.items()))
    print('\n'.join(out))
    if problems:
        print('PROBLEMS (nothing is read):\n  ' + '\n  '.join(problems))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
