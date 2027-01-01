"""Item 189 (experiments_md 20261003_05 §5): on which Waymo val cars does the class definition cost AP? The cost O2 - R12 split over the cars inside and outside R12's length interval,
with the credit per car of item182_waymo_gap_by_car.py (an exact split of the area under the interpolated precision-recall curve). ANALYSIS, CPU, saved predictions.

    python3 analysis/item189_split.py /storage/item189 [--workers 6]
"""
import argparse
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import item182_waymo_gap_by_car as V  # noqa: E402

MIN, MAX = 2.75, 5.55
OUT, WB = TOOLS.parent / 'output', Path('/storage/wandb')
IN_RUN, R12 = 'files/eval/eval_with_train/epoch_7/val/result.pkl', 'da-ieee-access-analysis/factorswap-n2w/centerpoint-factorswap-n2w-r12-classlength/'
ROWS = {('O', 666): (WB / 'run-20261104_145730-026efrl5' / IN_RUN, 65.63), ('O', 667): (WB / 'run-20261105_115835-d85729y1' / IN_RUN, 65.62),
        ('R12', 666): (WB / 'run-20270101_110104-cf4fhdz4' / IN_RUN, 62.79), ('R12', 667): (WB / 'run-20270101_110106-kybi4keo' / IN_RUN, 62.76),
        ('O_A', 666): (OUT / V.ROWS['O_A'][666], 65.76), ('O_A', 667): (OUT / V.ROWS['O_A'][667], 65.85),
        ('R12_A', 666): (OUT / R12 / 'i189_r12_s666_adabn/eval/epoch_7/i189_r12_s666_adabn/result.pkl', 62.93),
        ('R12_A', 667): (OUT / R12 / 'i189_r12_s667_adabn/eval/epoch_7/i189_r12_s667_adabn/result.pkl', 62.95)}


def split(better, worse, masks):
    """Contribution of each group of cars to the difference of the two areas, in AP: the contributions of a partition add up to the total."""
    return {k: 100.0 * float((better - worse)[m].sum()) / len(better) for k, m in masks.items()}


def main():
    p = argparse.ArgumentParser(); p.add_argument('out', type=Path); p.add_argument('--workers', type=int, default=6); a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    missing = [str(f) for f, _ in ROWS.values() if not f.exists()]; assert not missing, missing
    import _init_path  # noqa: F401
    import waymo_target_residual as W
    gt_all = W.load_gt(); frames = [r['frame_id'] for r in pickle.load(open(ROWS['O', 666][0], 'rb'))]; gt, off, att, n = {}, {}, [], 0
    for f in frames:
        g = gt_all[f]; gt[f] = g['boxes']; off[f] = n; n += len(g['boxes']); att.append(V.attributes(g['boxes'], g['npts']))
    att = np.concatenate(att); ref = str(a.out / 'gt.npz'); np.savez(ref, gt=gt, off=off, n=n); del gt_all
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=1) as pool:
        got = {(k, s): o for k, s, o in pool.imap_unordered(V.one, [(k, s, str(f), ref) for (k, s), (f, _) in ROWS.items()], chunksize=1)}
    shift = {k: got[k][0.7][1] - logged for k, (_, logged) in ROWS.items()}                     # this matching reads every row lower than the evaluator; the difference of two rows needs it equal
    print('R40 here minus logged:', {k: round(v, 2) for k, v in shift.items()}); assert max(shift.values()) - min(shift.values()) < 0.1 and max(map(abs, shift.values())) < 1.0
    length = att[:, 2]; inside = (length >= MIN) & (length < MAX); masks = {'all': np.ones(n, bool), 'inside': inside, 'below %.2f m' % MIN: length < MIN, 'from %.2f m' % MAX: length >= MAX}
    print('%d cars; %s' % (n, ', '.join('%s %.1f %%' % (k, 100 * m.mean()) for k, m in masks.items())))
    for tag, t in (('as trained', ''), ('AdaBN', '_A')):
        for thr in (0.7, 0.5):
            r = [split(got['O' + t, s][thr][0], got['R12' + t, s][thr][0], masks) for s in (666, 667)]; f = [[float((got[d + t, s][thr][0][m] > 0).mean()) for d in ('O', 'R12') for s in (666, 667)] for m in masks.values()]
            print('\n%s, IoU %.1f\n| cars | cost O - R12 (AP), 666 / 667 | found by O, 666 / 667 | found by R12 |\n|---|---|---|---|' % (tag, thr))
            for (k, _), q in zip(masks.items(), f):
                print('| %s | %.2f / %.2f | %.3f / %.3f | %.3f / %.3f |' % (k, r[0][k], r[1][k], *q))


if __name__ == '__main__':
    main()
