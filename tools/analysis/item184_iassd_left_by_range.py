"""Item 184 A (experiments_md 20261003_05 §5): how much of IA-SSD's sensor cost on Waymo is left after accumulation, by distance (nuScenes->Waymo)?

ANALYSIS ONLY: Waymo val labels are read to diagnose. CPU, saved predictions, no inference. The credit of item 182 (one value per car) for the
detectors of the paper's IA-SSD table (the authors' layers), as trained: O Waymo oracle, L / P the oracle's twins trained on clouds thinned at random /
to nuScenes' scan pattern, A1 nuScenes single frames, EQ accumulated at a single frame's density, R accumulated.

    python3 analysis/item184_iassd_left_by_range.py OUT_DIR [--workers 6]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import item182_waymo_gap_by_car as I  # noqa: E402

W = 'da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo/'; N = 'da-ieee-access-analysis/item167/iassd-pb-evalonly-n2w/'
OLD = W + '20261204_i97/eval/epoch_7/val/'
ROWS = {'O': {666: OLD + 'i97_W_O_s666_30417_r1/result.pkl', 667: OLD + 'i97_W_O_s667_30882_r1/result.pkl'},
        'L': {666: I.tag(W, 7, 'i160_W_L_none_38634_s666'), 667: I.tag(W, 7, 'i160_W_L_none_40093_s667')},
        'P': {666: I.tag(W, 7, 'i160_W_Pn_none_42811_s666'), 667: I.tag(W, 7, 'i160_W_Pn_none_42812_s667')},
        'A1': {666: I.tag(N, 20, 'i166_A1R_W_A1_none_30422_s666'), 667: I.tag(N, 20, 'i166_A1R_W_A1_none_30491_s667')},
        'EQ': {666: I.tag(N, 20, 'i166_EQ_W_EQ_none_44513_s666'), 667: I.tag(N, 20, 'i166_EQ_W_EQ_none_44514_s667')},
        'R': {666: I.tag(N, 20, 'i166_A1R_W_R_none_40374_s666'), 667: I.tag(N, 20, 'i166_A1R_W_R_none_40375_s667')}}
GAPS = [('sensor O-P', 'O', 'P'), ('  scan L-P', 'L', 'P'), ('accumulation R-A1', 'R', 'A1'), ('  pattern EQ-A1', 'EQ', 'A1'), ('  density R-EQ', 'R', 'EQ'), ('all left O-R', 'O', 'R')]
CUTS = [('0-20', 0, 20), ('20-35', 20, 35), ('35-50', 35, 50), ('50+', 50, 1e9)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    import multiprocessing as mp
    gt = '/home/koyama/data/item182/gt.npz'; jobs = [(n, s, str(TOOLS.parent / 'output' / p), gt) for n, d in ROWS.items() for s, p in d.items()]
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=1) as pool:
        got = {(k, s): o for k, s, o in pool.imap_unordered(I.one, jobs, chunksize=1)}
    r = np.load('/home/koyama/data/item182/credits.npz')['att'][:, 0]; Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / 'credits_iassd.npz', **{'%s_%d_%d' % (k, s, int(100 * t)): o[t][0] for (k, s), o in got.items() for t in o})
    for t in (0.7, 0.5):
        print('\n# IoU %.1f, mean (seed 666 / 667), contributions in AP\n| gap | all | %s |\n|%s' % (t, ' | '.join('%s m' % c[0] for c in CUTS), '---|' * 6)); val = {}
        for nm, x, y in GAPS:
            d = [100 * (got[x, s][t][0] - got[y, s][t][0]) for s in (666, 667)]
            val[nm] = np.array([[e.mean()] + [e[(r >= lo) & (r < hi)].sum() / len(e) for _, lo, hi in CUTS] for e in d])
        val['sensor left'] = val['sensor O-P'] - val['accumulation R-A1']
        for nm, v in val.items():
            print('| %s | %s |' % (nm, ' | '.join('%.2f (%.2f / %.2f)' % (v[:, i].mean(), v[0, i], v[1, i]) for i in range(5))))


if __name__ == '__main__':
    main()
