"""Item 99 (a), the values behind tab:main at IoU 0.7 and 0.5 (the paper session's referee pass, 2026-12-05): for every row,
the run, its method control(s), the source-only control and the target oracle, Car BEV / 3D AP_R40 per seed and mean.
ANALYSIS: target labels score only. Host python, logs only (4 decimals; KITTI moderate, elsewhere the all-object column;
PandaSet rows rule A in PandarGT's cone, from the rule-A outputs).

    python3 analysis/item99_tabmain_values.py

Gate: each value's IoU 0.7 BEV equals the value on record (the manuscript's per-seed values or T05) within 0.006.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import iou05_audit as A  # noqa: E402

I84 = '/home/koyama/data/item84/%s.log'
S1 = '/home/koyama/data/item99/table_s1/rows/%s.json'
PS = TOOLS / 'logs' / 'output_38396_i99ps.txt'


def job(j, i=-1, col=0):
    return ('job', j, i, col)


def log(name, col=0):
    return ('log', I84 % name, -1, col)


def rule_a(label):
    return ('ps', label)


def s1row(name):
    return ('s1', S1 % name)


N, K = 0, 1
# setting -> [(role, [(seed label, source, value on record at 0.7 BEV)])]
ROWS = [
    ('P_s->N', [
        ('run lattice thinning', [('666', job(28034), 33.93), ('667', job(28279), 34.28)]),
        ('target-density control', [('666', job(28041), 28.57), ('667', job(28280), 28.24)]),
        ('equal-density control', [('666', job(31539), 27.89), ('667', job(31550), 27.75)]),
        ('source-only (printed: 26389 + 26533)', [('26389', log('p2n_none_26389'), 27.37), ('26533', log('p2n_none_26533'), 27.32)]),
        ('source-only, seed 667 (32124)', [('32124', log('p2n_none_32124'), 27.38)]),
        ('nuScenes oracle', [('25743 (25768)', job(25768), 44.98), ('31818', job(31818), 44.91)]),
    ]),
    ('W->N', [
        ('run lattice thinning', [('666', job(27807), 36.12), ('667', job(27840), 36.30)]),
        ('target-density control', [('666', job(27850), 31.14), ('667', job(28278), 30.69)]),
        ('equal-density control', [('666', job(31823), 30.55), ('667', job(31824), 30.78)]),
        ('source-only printed (26398, 1 GPU x 6)', [('666', job(26398), 27.67)]),
        ('source-only, run layout 2 x 3 (31624 / 31811)', [('666', log('w2n_none_31624'), 26.58), ('667', log('w2n_none_31811'), 25.85)]),
        ('nuScenes oracle', [('25743 (25768)', job(25768), 44.98), ('31818', job(31818), 44.91)]),
    ]),
    ('L->N', [
        ('run (item 94)', [('666', job(38277), 34.62), ('667', job(38278), 34.56)]),
        ('teacher under AdaBN (27287 z4hl1gev, one seed)', [('666', ('wandb', 27287, 'z4hl1gev', N), 28.93)]),
        ('source-only (25835 / 27172)', [('666', job(25835), 23.17), ('667', job(27172), 25.05)]),
        ('nuScenes oracle', [('25743 (25768)', job(25768), 44.98), ('31818', job(31818), 44.91)]),
    ]),
    ('N->K', [
        ('teacher = accumulation run', [('666', job(27468, col=K), 73.70), ('667', job(27804, col=K), 72.68)]),
        ('student (self-training)', [('666', job(27566, col=K), 76.66), ('667', job(28283, col=K), 76.63)]),
        ('source-only (i33f, 3 seeds)', [('666', job(32206, 0, K), 41.57), ('667', job(32206, 1, K), 31.76),
                                         ('668', job(32208, 0, K), 33.61)]),
        ('KITTI oracle (3 seeds)', [('666', job(26843, col=K), 80.33), ('667', job(31817, col=K), 78.79),
                                    ('668', job(38091, col=K), 80.68)]),
    ]),
    ('N->W', [
        ('student', [('666', job(27704), 55.66), ('667', job(28563), 55.71)]),
        ('teacher (27596)', [('666', job(27596), 51.58)]),
        ('source-only (3 seeds)', [('666', log('n2w_none_25743'), 2.20), ('667', log('n2w_none_31818'), 1.33),
                                   ('668', log('n2w_none_32207'), 0.86)]),
        ('source-only under AdaBN (3 seeds)', [('666', log('n2w_ada_25743'), 45.30), ('667', log('n2w_ada_31818'), 44.69),
                                               ('668', log('n2w_ada_32207'), 45.36)]),
        ('Waymo oracle (27179)', [('666', job(27179), 65.92)]),
    ]),
    ('P_s->P_f (rule A, cone)', [
        ('run accumulation', [('666', rule_a('PsPf run 29327 s666 (cone)'), 80.08), ('667', rule_a('PsPf run 29602 s667 (cone)'), 79.55)]),
        ('source-only = control', [('666', rule_a('PsPf ctrl 26389 s666 (cone)'), 71.99), ('667', rule_a('PsPf ctrl 32124 s667 (cone)'), 69.27)]),
        ('PandarGT oracle (29328 / 29603 on flash)', [('666', s1row('PandarGT__O__666'), 81.75), ('667', s1row('PandarGT__O__667'), 81.50)]),
    ]),
]


def value(src, cache):
    """(bev07, 3d07, bev05, 3d05)"""
    kind = src[0]
    if kind in ('job', 'log', 'wandb'):
        key = src[1]
        if key not in cache:
            if kind == 'log':
                cache[key] = A.blocks(open(key, errors='replace').read().replace('\r', '\n').split('\n'))
            else:
                cache[key] = A.read_job(key)[0] or []
        B = cache[key]
        b = [x for x in B if x['wandb'] == src[2]][-1] if kind == 'wandb' else B[src[2]]
        c = src[3]
        return b['c07'][0][c], b['c07'][1][c], b['c05'][0][c], b['c05'][1][c]
    if kind == 'ps':
        if 'ps' not in cache:
            cache['ps'] = {}
            for line in open(PS, errors='replace'):
                m = re.match(r'^(Ps\S+ \S+ \d+ s\d+ \(\w+\))\s+([\d.]+) / +([\d.]+) +([\d.]+) / +([\d.]+) +IoU 0.5: +([\d.]+) / +([\d.]+) +([\d.]+) / +([\d.]+)', line)
                if m:
                    v = [float(x) for x in m.groups()[1:]]
                    cache['ps'][m.group(1)] = (v[2], v[3], v[6], v[7])     # Car BEV / 3D columns (after the bbox pair)
        return cache['ps'][src[1]]
    r = json.load(open(src[1]))
    return r['bev_0.7'], r['3d_0.7'], r['bev_0.5'], r['3d_0.5']


def main():
    cache, problems = {}, []
    for setting, roles in ROWS:
        print('== %s' % setting)
        for role, seeds in roles:
            vals = []
            for lab, src, rec in seeds:
                v = value(src, cache)
                if abs(v[0] - rec) > 0.006:
                    problems.append('%s / %s / %s: IoU 0.7 BEV %.4f vs %.2f' % (setting, role, lab, v[0], rec))
                vals.append((lab, v))
            mean = [sum(v[k] for _, v in vals) / len(vals) for k in range(4)]
            print('  %-46s 0.7 %6.2f / %5.2f | 0.5 %6.2f / %5.2f   per seed (0.7 BEV / 3D; 0.5 BEV / 3D): %s' % (
                role, mean[0], mean[1], mean[2], mean[3],
                '; '.join('%s %.2f / %.2f; %.2f / %.2f' % (lab, *v) for lab, v in vals)))
    if problems:
        print('PROBLEMS:\n  ' + '\n  '.join(problems))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
