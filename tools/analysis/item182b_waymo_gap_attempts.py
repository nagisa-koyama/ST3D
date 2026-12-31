"""Item 182b: the credits of item 182 for the other swapped factors and for the earlier nuScenes->Waymo attempts. ANALYSIS ONLY, CPU.

    python3 analysis/item182b_waymo_gap_attempts.py /home/koyama/data/item182 [--workers 7]      (after item182_waymo_gap_by_car.py)
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import item182_waymo_gap_by_car as M  # noqa: E402

A, W2W, AN = M.A, M.W2W, 'da-ieee-access-analysis/'
WB = '/home/koyama/data/wandb/run-%s/files/eval/eval_with_train/epoch_20/val/result.pkl'
LEG = A + 'centerpoint-accum-legaldepth%s-nuscenes2waymo/%s/eval/epoch_20/val/%s/result.pkl'
GBST = A + 'centerpoint-gblobs-accum-legaldepth-st3d-nuscenes2waymo/'
GBS = A + 'centerpoint-gblobs-sourceonly-nuscenes2waymo/'
LN = AN + 'item74/centerpoint-item74-nuscenes2waymo-ln/20261129_item74/eval/epoch_20/val/i74_w_ln_s%d/result.pkl'
ROWS = {
    'R7_A': {666: M.tag(W2W, 7, 'i115_waymo_R7_s666_31621_ada'), 667: M.tag(W2W, 7, 'i115_waymo_R7_s667_31812_ada')},
    'R7r_A': {666: M.tag(W2W, 7, 'i115_waymo_R7r_s666_32442_ada'), 667: M.tag(W2W, 7, 'i115_waymo_R7r_s667_32457_ada')},
    'R9_A': {666: M.tag(W2W, 7, 'i115_waymo_R9_s666_31622_ada'), 667: M.tag(W2W, 7, 'i115_waymo_R9_s667_31813_ada')},
    'GB': {666: GBS + 'i161/eval/epoch_20/val/i161_GB_27263/result.pkl', 667: GBS + 'i161/eval/epoch_20/val/i161_GB_27656/result.pkl'},
    'GB_ACC': {666: M.tag(GBS, 20, 'i44_wT27471_none'), 667: GBS + '20261108_i39/eval/epoch_20/val/i39_waymo_t27619/result.pkl'},
    'GB_ST': {666: M.tag(GBST, 20, 'i44_wS27704_none'), 667: M.tag(GBST, 20, 'i44_wS28563_none')},
    'LN': {666: LN % 666, 667: LN % 667},
    'DTSINT': {666: M.S2W + '20260922_sourceonly/eval/epoch_20/val/i51_D0_waymo/result.pkl'},
    'ACC15': {666: LEG % ('', '20261108_i39', 'i39_waymo_t27468'), 667: LEG % ('', '20261108_i39', 'i39_waymo_t27804')},
    'disp': {666: LEG % ('-disp', '20261008_disp', 'waymo_ep20')},
    'future': {666: LEG % ('-dispfut', '20261008_dispfut', 'waymo_ep20')},
    'depthmix': {666: LEG % ('-depthmix', '20261009_hyp', 'waymo_ep20')},
    'zbuffer': {666: LEG % ('-zbuffer', '20261009_hyp', 'waymo_ep20')},
    'level': {666: LEG % ('-level', '20261009_hyp', 'waymo_ep20')},
    'voxz30': {666: LEG % ('-voxz30', '20261009_hyp', 'waymo_ep20')},
    'trackagg': {666: LEG % ('-trackagg', '20261014_trackagg', 'waymo_e20')},
    'sampler': {666: WB % '20261008_114811-f4bvm663'},
    'reloc7': {666: WB % '20261019_213731-lvbo8w6q'}, 'reloc8': {666: WB % '20261022_121814-ztp9zy3s'},
}
# (label, better, worse); names absent from ROWS come from item 182's credits.npz
GAPS = [('labelled range', 'O_A', 'R7_A'), ('as many labels at random', 'O_A', 'R7r_A'), ('background halved', 'O_A', 'R9_A'),
        ('GBlobs - S under AdaBN', 'GB', 'S_A'), ('LN - S under AdaBN', 'LN', 'S_A'), ('DTS interpolation - S', 'DTSINT', 'S'),
        ('accumulation 15/10 - S under AdaBN', 'ACC15', 'S_A'), ('GBlobs + acc - GBlobs', 'GB_ACC', 'GB'), ('GBlobs + acc - acc 15/10', 'GB_ACC', 'ACC15'),
        ('GBlobs student - student', 'GB_ST', 'ST'), ('displacement', 'disp', 'ACC15'), ('future - disp', 'future', 'disp'),
        ('mixed depth', 'depthmix', 'ACC15'), ('z-buffer', 'zbuffer', 'ACC15'), ('levelled', 'level', 'ACC15'), ('voxel height x2', 'voxz30', 'ACC15'),
        ('track aggregation', 'trackagg', 'ACC15'), ('learned sampler - disp', 'sampler', 'disp'), ('relocation v7 - GBlobs + acc', 'reloc7', 'GB_ACC'),
        ('relocation v8 - GBlobs + acc', 'reloc8', 'GB_ACC')]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=7); a = ap.parse_args()
    out = Path(a.out); base = TOOLS.parent / 'output'; z = np.load(out / 'credits.npz'); att = z['att']; n = len(att)
    jobs = [(k, s, p if p.startswith('/') else str(base / p), str(out / 'gt.npz')) for k, d in ROWS.items() for s, p in d.items()]
    missing = [j[2] for j in jobs if not Path(j[2]).exists()]
    assert not missing, 'missing predictions:\n' + '\n'.join(missing)
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=1) as pool:
        new = {(k, s): o for k, s, o in pool.imap_unordered(M.one, jobs, chunksize=1)}
    np.savez_compressed(out / 'credits_b.npz', **{'%s_%d_%d' % (k, s, int(100 * t)): o[t][0] for (k, s), o in new.items() for t in o})

    def credit(k, s, t):
        return new[k, s][t][0] if (k, s) in new else z['%s_%d_%d' % (k, s, int(100 * t))] if '%s_%d_%d' % (k, s, int(100 * t)) in z else None
    far = att[:, 0] >= 50; sparse = (att[:, 1] >= 1) & (att[:, 1] < 50); long_ = att[:, 2] >= 5.4
    views = [('all', np.ones(n, bool)), ('0-20 m', att[:, 0] < 20), ('20-35 m', (att[:, 0] >= 20) & (att[:, 0] < 35)),
             ('35-50 m', (att[:, 0] >= 35) & ~far), ('50+ m', far), ('1-9 pts', sparse & (att[:, 1] < 10)), ('10-49 pts', sparse & (att[:, 1] >= 10)),
             ('50-199 pts', (att[:, 1] >= 50) & (att[:, 1] < 200)), ('200+ pts', att[:, 1] >= 200), ('50+ m and 1-49 pts', far & sparse),
             ('5.4+ m long', long_), ('neither', ~long_ & ~(far & sparse))]
    for t in (0.7, 0.5):
        print('\n# BEV IoU %.1f, contribution in AP points: mean (each seed)' % t)
        print('| difference | %s |\n|%s' % (' | '.join(v[0] for v in views), '---|' * (len(views) + 1)))
        print('| share of cars | %s |' % ' | '.join('%.1f%%' % (100 * m.mean()) for _, m in views))
        for g, x, y in M.GAPS + GAPS:
            d = [100 * (credit(x, s, t) - credit(y, s, t)) for s in (666, 667) if credit(x, s, t) is not None and credit(y, s, t) is not None]
            print('| %s (%d) | %s |' % (g, len(d), ' | '.join('%.2f (%s)' % (np.mean([v[m].sum() / n for v in d]), ', '.join('%.2f' % (v[m].sum() / n) for v in d))
                                                           for _, m in views)))


if __name__ == '__main__':
    main()
