"""Item 159 diagnostic (experiments_md 20261003_05 §5 item 159): ANALYSIS. Pseudo-labels per pass of the W->N rows.

nuScenes TRAIN labels are read to explain a count, never to choose a setting, an epoch or a rerun.
Every STRIDE-th TRAIN frame, all azimuths, per row and stored pass (ps_label_e<k>.pkl):
  - Car positives, labelled cars with at least one LiDAR point, precision and recall at BEV IoU 0.5 and 0.7;
  - false positives on a labelled object of any class (BEV IoU >= 0.1) against background;
  - pairs of Car positives at BEV IoU > 0.1 per frame (duplicates: a fault of the ensemble if large);
  - share of Car positives under 20 m / 20-40 m / over 40 m, and the median score.
The matching is item 131's (`item131_pl_quality.frame_stats`, tests/test_item131_pl_quality.py).

    python analysis/item159_pl_quality_w2n.py --out /home/koyama/data/item159/pl_quality_s.tsv --row S666=2ct9vu4p ...
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _init_path  # noqa: F401,E402
from item131_pl_quality import bev_iou_fn, frame_stats, pass_files  # noqa: E402

INFOS = '/home/koyama/data/nuscenes_full_v_1_0/v1.0-trainval/nuscenes_infos_10sweeps_train.pkl'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', action='append', required=True, help='NAME=runid')
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--passes', default='', help='comma list; empty = every stored pass')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    gt = {}
    for info in pickle.load(open(INFOS, 'rb'))[::args.stride]:
        m = info['num_lidar_pts'] > 0
        gt[Path(info['lidar_path']).stem] = (np.asarray(info['gt_boxes'][m][:, :7], dtype=np.float64), info['gt_names'][m])
    iou_fn = bev_iou_fn()
    cols = ('row pass frames car_pos car_gt prec@0.5 prec@0.7 rec@0.5 rec@0.7 fp_near@0.7 fp_bg@0.7 dup_pairs under20 20to40 over40 '
            'med_score ped_pos ped_gt ped_prec@0.5').split()
    with open(args.out, 'w') as fo:
        print('\t'.join(cols), file=fo, flush=True)
        for spec in args.row:
            name, rid = spec.split('=')
            for k, path in pass_files([rid]).items():
                if args.passes and str(k) not in args.passes.split(','):
                    continue
                ps_all = pickle.load(open(path, 'rb'))
                car, ped, rng, sc = {}, {}, [], []
                for fid, (gb, gn) in gt.items():
                    ps = np.asarray(ps_all[fid]['gt_boxes'], dtype=np.float64).reshape(-1, 9)
                    for acc, lab, cname, thrs in ((car, 1, 'car', (0.5, 0.7)), (ped, 2, 'pedestrian', (0.5,))):
                        for kk, vv in frame_stats(ps, gb, gn, lab, cname, iou_fn, thrs).items():
                            acc[kk] = acc.get(kk, 0) + vv
                    c = ps[ps[:, 7] == 1]
                    rng.append(np.linalg.norm(c[:, :2], axis=1))
                    sc.append(c[:, 8])
                n, p, r = len(gt), max(car['pos'], 1), np.concatenate(rng)
                v = [car['pos'] / n, car['gt'] / n, car['tp@0.5'] / p, car['tp@0.7'] / p, car['rec@0.5'] / car['gt'],
                     car['rec@0.7'] / car['gt'], car['near'] / p, car['bg'] / p, car['dup_pairs'] / n, np.mean(r < 20),
                     np.mean((r >= 20) & (r < 40)), np.mean(r >= 40), np.median(np.concatenate(sc)), ped['pos'] / n, ped['gt'] / n,
                     ped['tp@0.5'] / max(ped['pos'], 1)]
                line = '\t'.join([name, str(k), str(n)] + ['%.4f' % x for x in v])
                print(line, file=fo, flush=True)
                print(line, flush=True)


if __name__ == '__main__':
    main()
