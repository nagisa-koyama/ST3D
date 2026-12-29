"""Compare two self-training pseudo-label files (`ps_label_e<k>.pkl`), e.g. a new seed's epoch-0 labels against the
stored labels of an earlier row on the same frozen teacher (experiments_md 20261003_05 §5 item 108: a second student seed
must label exactly as the first did, so the code drift since the first row is shown not to reach the labels).

    python3 analysis/ps_label_compare.py <a.pkl> <b.pkl> [--out <json>] [--tol 0.01] [--min_identical 0.99]
                                         [--max_count_diff N]

Each file maps frame_id -> entry with entry['gt_boxes'] (N, 9): x, y, z, dx, dy, dz, heading, label, score. The label
carries the pipeline's sentinels: +c positive of class c, -c the ignore band of class c, -99 class-less ignore.
A frame is IDENTICAL when both files hold the same number of boxes and, after sorting each frame's rows by (label, -score,
x, y), every value agrees within --tol. Verdict PASS when (1) the frame sets are equal, (2) at least 99 % of frames are
identical, and (3) every per-label total (each positive class, each ignore class, -99) agrees within 0.5 % (relative, or
exactly when a total is below 200). Exit 0 on PASS, 1 on FAIL. Reads files only.
--min_identical / --max_count_diff set the bar from two runs of ONE code on the same teacher (item 108: 29334 vs 30213 agree
on 76.3 % of frames, 642 count-differing; GPU run-to-run variation moves teacher scores in the fifth decimal, so boxes near a
cut fall on either side). The 0.99 default fails such a pair.
"""
import argparse
import json
import pickle
import sys

import numpy as np

FRAME_SHARE = 0.99
TOTAL_REL = 0.005
SMALL_TOTAL = 200


def boxes_of(entry):
    b = np.asarray(entry['gt_boxes'], dtype=np.float64)
    if b.size == 0:
        return np.zeros((0, 9))
    return b.reshape(-1, 9)


def sort_rows(b):
    if len(b) == 0:
        return b
    order = np.lexsort((b[:, 1], b[:, 0], -b[:, 8], b[:, 7]))
    return b[order]


def label_totals(files):
    tot = {}
    for e in files.values():
        b = boxes_of(e)
        if len(b) == 0:
            continue
        lab, cnt = np.unique(np.round(b[:, 7]).astype(int), return_counts=True)
        for k, n in zip(lab.tolist(), cnt.tolist()):
            tot[k] = tot.get(k, 0) + n
    return tot


def totals_agree(ta, tb):
    bad = {}
    for k in sorted(set(ta) | set(tb)):
        a, b = ta.get(k, 0), tb.get(k, 0)
        if max(a, b) < SMALL_TOTAL:
            ok = a == b
        else:
            ok = abs(a - b) <= TOTAL_REL * max(a, b)
        if not ok:
            bad[str(k)] = [a, b]
    return bad


def compare(a, b, tol=0.01, min_identical=FRAME_SHARE, max_count_diff=None):
    fa, fb = set(a), set(b)
    common = sorted(fa & fb, key=str)
    count_diff, value_diff, max_abs = [], [], 0.0
    for f in common:
        x, y = sort_rows(boxes_of(a[f])), sort_rows(boxes_of(b[f]))
        if x.shape != y.shape:
            count_diff.append(f)
            continue
        if len(x):
            d = float(np.max(np.abs(x - y)))
            max_abs = max(max_abs, d)
            if d > tol:
                value_diff.append(f)
    n = len(common)
    identical = n - len(count_diff) - len(value_diff)
    ta, tb = label_totals(a), label_totals(b)
    bad_tot = totals_agree(ta, tb)
    res = dict(frames_a=len(fa), frames_b=len(fb), only_a=len(fa - fb), only_b=len(fb - fa), common=n,
               frames_count_diff=len(count_diff), frames_value_diff=len(value_diff),
               identical_share=(identical / n) if n else 0.0, max_abs_diff_identical_count=max_abs, tol=tol,
               totals_a={str(k): v for k, v in sorted(ta.items())}, totals_b={str(k): v for k, v in sorted(tb.items())},
               totals_disagree=bad_tot, examples_count_diff=[str(f) for f in count_diff[:5]],
               examples_value_diff=[str(f) for f in value_diff[:5]])
    res.update(min_identical=min_identical, max_count_diff=max_count_diff)
    res['pass'] = bool(fa == fb and n > 0 and res['identical_share'] >= min_identical and not bad_tot
                       and (max_count_diff is None or len(count_diff) <= max_count_diff))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--out', default=None)
    ap.add_argument('--tol', type=float, default=0.01)
    ap.add_argument('--min_identical', type=float, default=FRAME_SHARE)
    ap.add_argument('--max_count_diff', type=int, default=None)
    args = ap.parse_args(argv)
    a = pickle.load(open(args.a, 'rb'))
    b = pickle.load(open(args.b, 'rb'))
    res = compare(a, b, args.tol, args.min_identical, args.max_count_diff)
    res.update(file_a=args.a, file_b=args.b)
    txt = json.dumps(res, indent=1)
    print(txt)
    if args.out:
        open(args.out, 'w').write(txt + '\n')
    print('VERDICT', 'PASS' if res['pass'] else 'FAIL')
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
