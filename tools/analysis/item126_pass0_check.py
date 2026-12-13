"""Item 126's pass-0 check, AMENDED bar (experiments_md 20261003_05 §5 item 126; amendment approved by this session's user
2026-12-13 after the first bar failed on GPU run-to-run noise: rows 39992 / 39993 matched the cut job's 230,001 boxes within
4e-4 in score, ~0.03 % of boxes changed, and the two rows differed from each other as much). CPU, a minute.

    python item126_pass0_check.py <cut job's file (apply_pseudo_label_cuts.py --out)> <row's ps_label_e0.pkl>

Boxes are matched by position within each frame: same class (|label|, so the ignore band's negative labels match their
class), centre within 5 cm, nearest first. PASS needs all four:
  1. the same frames;
  2. per class, positives and ignored boxes per frame equal to 0.01;
  3. every matched pair's score within 0.001;
  4. unmatched boxes at most 0.1 % of each file's boxes.
Exit 0 on PASS, 1 otherwise."""
import json
import pickle
import sys

import numpy as np

CLASSES = ('Car', 'Pedestrian', 'Cyclist')
MATCH_M, COUNT_TOL, SCORE_TOL, UNMATCHED_SHARE = 0.05, 0.01, 0.001, 0.001


def match_frame(a, b):
    """Greedy nearest matching of boxes a to b (same |label|, centre < MATCH_M). Returns (score diffs, unmatched a, unmatched b)."""
    used = np.zeros(len(b), bool)
    diffs, un_a = [], 0
    la, lb = np.abs(a[:, 7]).astype(int), np.abs(b[:, 7]).astype(int)
    for i in range(len(a)):
        cand = np.where((lb == la[i]) & ~used)[0]
        if len(cand):
            d = np.linalg.norm(b[cand, :3] - a[i, :3], axis=1)
            k = int(np.argmin(d))
            if d[k] < MATCH_M:
                used[cand[k]] = True
                diffs.append(abs(float(a[i, 8]) - float(b[cand[k], 8])))
                continue
        un_a += 1
    return diffs, un_a, int((~used).sum())


def per_frame_counts(ps):
    n = max(len(ps), 1)
    out = {}
    for k, c in enumerate(CLASSES):
        out[c] = (sum(int(np.sum(v['gt_boxes'][:, 7] == k + 1)) for v in ps.values()) / n,
                  sum(int(np.sum(v['gt_boxes'][:, 7] == -(k + 1))) for v in ps.values()) / n)
    return out


def check(cut, row):
    frames_equal = set(cut) == set(row)
    cc, cr = per_frame_counts(cut), per_frame_counts(row)
    counts_ok = all(abs(cc[c][i] - cr[c][i]) <= COUNT_TOL for c in CLASSES for i in (0, 1))
    diffs, un_r, un_c = [], 0, 0
    for k in set(cut) & set(row):
        d, ur, uc = match_frame(row[k]['gt_boxes'], cut[k]['gt_boxes'])
        diffs += d
        un_r += ur
        un_c += uc
    n_r = sum(len(v['gt_boxes']) for v in row.values())
    n_c = sum(len(v['gt_boxes']) for v in cut.values())
    max_d = max(diffs) if diffs else 0.0
    res = {'frames_equal': frames_equal, 'frames': [len(cut), len(row)],
           'per_frame_counts_cut': cc, 'per_frame_counts_row': cr, 'counts_ok': counts_ok,
           'matched': len(diffs), 'max_score_diff': max_d, 'scores_ok': max_d <= SCORE_TOL,
           'unmatched_row': un_r, 'unmatched_cut': un_c, 'boxes_row': n_r, 'boxes_cut': n_c,
           'unmatched_ok': un_r <= UNMATCHED_SHARE * n_r and un_c <= UNMATCHED_SHARE * n_c}
    res['pass'] = bool(frames_equal and counts_ok and res['scores_ok'] and res['unmatched_ok'])
    return res


def main():
    cut, row = (pickle.load(open(p, 'rb')) for p in sys.argv[1:3])
    res = check(cut, row)
    print(json.dumps(res))
    print('PASS' if res['pass'] else 'FAIL')
    sys.exit(0 if res['pass'] else 1)


if __name__ == '__main__':
    main()
