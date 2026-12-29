"""Label-free Pedestrian / Cyclist pseudo-label cut from the teacher's precision on the labelled SOURCE val.

The rule was pre-declared in experiments_md/20261004_01 §5c (2026-10-05) before any target result was
read. It replaces the S2 rows' Pedestrian / Cyclist cut 0.6, which had been chosen against target labels.
Since the user's decision B (2026-10-05, 20261004_01 §5e) the SAME rule applies to Car in new method rows;
count balance is no longer the Car rule. `--classes` selects the classes (default: all three).

  1. Teacher predictions: the teacher AS TRAINED (source BatchNorm statistics), run on the labelled source
     val split with its training input (sweep count), eval-mode view, score floor 0.0001. The predictions
     come from generate_pseudo_labels.py on a flat config whose target slot is the source val split
     (make_teacher_on_source_val_cfg.py); this script only reads the resulting ps_label_e0.pkl.
  2. Ground truth: source val boxes of the class, with >= 1 lidar point and centre inside the detection
     range (|x|, |y| <= 75.2 m). Predictions are restricted to the same range.
  3. Matching: per frame and class, predictions in descending score, each to the nearest unmatched GT of
     the same class with BEV centre distance <= 1.0 m. Unmatched predictions are false positives.
  4. Precision P(t) = matched / kept over predictions with score >= t, on t = 0.10, 0.11, ..., 0.95.
  5. Cut = the smallest grid t with P(t') >= 0.50 for every grid t' >= t that keeps >= 50 predictions.
     If none exists, the class is gated off: cut 1.01 (no positive pseudo-labels; its boxes between
     NEG_THRESH and the cut fall into the ignore band).

    python source_precision_cut.py <ps_label_e0.pkl on source val> [--infos <nuScenes val infos pkl>]
    python source_precision_cut.py <ps_label_e0.pkl on Waymo val> --dataset waymo   (a Waymo-source teacher)

With `--dataset waymo` the ground truth is Waymo val (`annos`: Vehicle -> Car, Pedestrian, Cyclist; >= 1 point by
`num_points_in_gt`; boxes `gt_boxes_lidar`, vehicle frame, the frame the Waymo loader serves) and frames are keyed by
`frame_id`. Everything else - range, matching, grid, the cut rule - is the same code.

With `--dataset lyft` (a Lyft-source teacher, experiments_md 20261003_05 §5 item 93) the ground truth is Lyft val
(`gt_names` car / pedestrian / bicycle, the nuScenes names above and Lyft's own map to the model classes; boxes
`gt_boxes`, the lidar frame, centre z). Lyft infos carry no point count, so ">= 1 lidar point" is counted here on the
keyframe cloud the loader reads at MAX_SWEEPS 1 (`<lyft root>/<lidar_path>`, x y z of the 5-column .bin), the analogue of
nuScenes' `num_lidar_pts`. Frames are keyed by the lidar_path stem, as the Lyft loader keys them.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

ALL_CLASSES = {1: ('Car', 'car'), 2: ('Pedestrian', 'pedestrian'), 3: ('Cyclist', 'bicycle')}  # model index, nuScenes name
WAYMO_NAMES = {'Car': 'Vehicle', 'Pedestrian': 'Pedestrian', 'Cyclist': 'Cyclist'}
WAYMO_VAL_INFOS = '../data/waymo/waymo_infos_val.pkl'
LYFT_ROOT = str(Path(__file__).resolve().parents[3] / 'data' / 'lyft' / 'trainval')
RANGE, MATCH_DIST, P_STAR, MIN_KEPT = 75.2, 1.0, 0.50, 50
GRID = np.round(np.arange(0.10, 0.951, 0.01), 2)


def frame_id(info):
    return info['lidar_path'].split('/')[-1][:-4]


def points_in_boxes(pts, boxes):
    """Points of pts (M, >=3) inside each box (N, >=7: x, y, z centre, dx, dy, dz, heading), per box."""
    out = np.zeros(len(boxes), int)
    for i, b in enumerate(np.asarray(boxes, dtype=np.float64)):
        d = pts[:, :3] - b[:3]
        r = 0.5 * np.hypot(b[3], b[4])
        d = d[(np.abs(d[:, 0]) <= r) & (np.abs(d[:, 1]) <= r)]
        c, s = np.cos(b[6]), np.sin(b[6])
        lx, ly = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
        out[i] = int(((np.abs(lx) <= b[3] / 2) & (np.abs(ly) <= b[4] / 2) & (np.abs(d[:, 2]) <= b[5] / 2)).sum())
    return out


def lyft_keyframe_points(path):
    """The keyframe cloud as LyftDataset.get_lidar_with_sweeps reads it: float32 records of 5, a trailing partial record
    dropped (some Lyft files end mid-record; item 93's first L->N rule-B job 38233 died on one)."""
    pts = np.fromfile(str(path), dtype=np.float32)
    return pts[: pts.shape[0] - pts.shape[0] % 5].reshape(-1, 5)


def gt_of(info, dataset, lyft_root=LYFT_ROOT):
    """(frame key, names, boxes, points per box) in the source's own vocabulary."""
    if dataset == 'lyft':
        names, boxes = np.asarray(info['gt_names']), np.asarray(info['gt_boxes']).reshape(-1, 7)
        pts = lyft_keyframe_points(Path(lyft_root) / info['lidar_path'])
        return frame_id(info), names, boxes, points_in_boxes(pts, boxes)
    if dataset == 'waymo':
        a = info['annos']
        return (info['frame_id'], np.asarray(a['name']), np.asarray(a['gt_boxes_lidar']).reshape(-1, 7),
                np.asarray(a['num_points_in_gt']))
    names = np.asarray(info['gt_names'])
    return (frame_id(info), names, np.asarray(info['gt_boxes']),
            np.asarray(info.get('num_lidar_pts', np.ones(len(names)))))


def match(pred_xy, scores, gt_xy):
    """Greedy by score; returns a bool per prediction (matched to a distinct GT within MATCH_DIST)."""
    hit = np.zeros(len(pred_xy), bool)
    if len(gt_xy) == 0 or len(pred_xy) == 0:
        return hit
    used = np.zeros(len(gt_xy), bool)
    for i in np.argsort(-scores):
        d = np.hypot(*(gt_xy - pred_xy[i]).T)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= MATCH_DIST:
            used[j] = True
            hit[i] = True
    return hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ps_label')
    ap.add_argument('--infos', default=None,
                    help='source val infos (default: nuScenes 10-sweep val, Waymo val with --dataset waymo, '
                         'Lyft val with --dataset lyft)')
    ap.add_argument('--dataset', choices=['nuscenes', 'waymo', 'lyft'], default='nuscenes')
    ap.add_argument('--lyft_root', default=LYFT_ROOT, help='Lyft trainval root (lidar_path is relative to it)')
    ap.add_argument('--classes', nargs='+', default=['Car', 'Pedestrian', 'Cyclist'])
    ap.add_argument('--extra_ps', nargs='*', default=[],
                    help='further ps_label files merged in (e.g. per-platform passes at different sweep counts)')
    args = ap.parse_args()
    CLASSES = {k: v for k, v in ALL_CLASSES.items() if v[0] in args.classes}
    if args.dataset == 'waymo':
        CLASSES = {k: (v[0], WAYMO_NAMES[v[0]]) for k, v in CLASSES.items()}
    if args.infos is None and args.dataset == 'lyft':
        args.infos = str(Path(args.lyft_root) / 'lyft_infos_val.pkl')
    if args.infos is None:
        args.infos = WAYMO_VAL_INFOS if args.dataset == 'waymo' else \
            '../data/nuscenes/v1.0-trainval/nuscenes_infos_10sweeps_val.pkl'
    ps = pickle.load(open(args.ps_label, 'rb'))
    for extra in args.extra_ps:
        more = pickle.load(open(extra, 'rb'))
        assert not set(more) & set(ps), 'the merged passes overlap'
        ps.update(more)
    infos = pickle.load(open(args.infos, 'rb'))
    rows = {c: [] for c in CLASSES}  # (score, matched)
    used_frames = 0
    for info in infos:
        if args.dataset == 'lyft' and frame_id(info) not in ps:   # skip the cloud read
            continue
        fid, names, gtb, npts = gt_of(info, args.dataset, args.lyft_root)
        if fid not in ps:
            continue
        used_frames += 1
        boxes = np.asarray(ps[fid]['gt_boxes']).reshape(-1, 9)
        for c, (_, nus) in CLASSES.items():
            g = gtb[(names == nus) & (npts >= 1)]
            g = g[(np.abs(g[:, 0]) <= RANGE) & (np.abs(g[:, 1]) <= RANGE)] if len(g) else g
            p = boxes[np.abs(boxes[:, 7]) == c]
            p = p[(np.abs(p[:, 0]) <= RANGE) & (np.abs(p[:, 1]) <= RANGE)]
            hit = match(p[:, :2], p[:, 8], g[:, :2] if len(g) else np.zeros((0, 2)))
            rows[c] += list(zip(p[:, 8], hit))
    print(f'source val frames read: {used_frames} of {len(infos)} ({args.dataset})')
    cuts = {}
    for c, (name, _) in CLASSES.items():
        a = np.array(rows[c], dtype=float).reshape(-1, 2)
        prec, kept = [], []
        for t in GRID:
            k = a[a[:, 0] >= t]
            kept.append(len(k))
            prec.append(k[:, 1].mean() if len(k) else np.nan)
        prec, kept = np.array(prec), np.array(kept)
        valid = kept >= MIN_KEPT
        cut = 1.01
        for i, t in enumerate(GRID):
            later = valid[i:]
            if valid[i] and np.all(prec[i:][later] >= P_STAR):
                cut = float(t)
                break
        cuts[name] = cut
        show = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
        curve = '  '.join(f'{t:.2f}:{prec[GRID == t][0]:.2f}({kept[GRID == t][0]})' for t in show)
        print(f'{name:10s} precision(kept) at t: {curve}')
        print(f'{name:10s} cut = {cut:.2f}' + ('  (gated off: precision never holds >= 0.50)' if cut > 1 else ''))
    print('cuts:', cuts)


if __name__ == '__main__':
    main()
