"""Item 125 (experiments_md 20261003_05 §5 item 125, design fixed 2026-12-13 21:20 JST, experiments_md f1eeecc, before any
number): which box term keeps item 51's DTS rows low in 3D at IoU 0.7 on nuScenes -> KITTI. ANALYSIS: reads KITTI val
labels. CPU only, from existing result files; nothing is retrained or rescored on a GPU.

    python3 analysis/item125_dts_box_terms.py [--json OUT.json] [--txt OUT.txt]

Gate: each result file is scored by kitti_eval_cpu.py (Car, moderate, R40) and must reproduce its recorded BEV / 3D within
0.05, or nothing is read. Method: item 53's matching, components and counterfactuals, unchanged (item60g2_box_terms.match,
item53_iassd_box_errors.paired): moderate Car GT, score >= 0.3, greedy by score, BEV IoU >= 0.5 within 4 m; rows compared
on the GT both matched; pass = 3D IoU >= 0.7. Comparisons a -> b (loss = pass(a) - pass(b); S_c = [pass(b, c -> GT) -
pass(b)] / loss): K1 S -> D per seed, K2 our row -> D per seed, K3 25743 -> D0, K4 D0 -> D (directions only).
Reading 1: "c accounts for the loss" if one single term has the largest S_c >= 0.5 at every seed; else the vertical / lhw
group at >= 0.5 at every seed; else "no single term"; a loss under 0.05 at any seed: "the paired boxes do not hold the loss".
Reading 2: item 53's direction words, kept where the seeds agree. Beside: median metric errors and D's pass rate with the
released DTS recipe's size offsets (SIZE_RES, KITTI - nuScenes mean size: a target statistic) applied to l, w, h.
Tests: tests/test_item125_dts_box_terms.py.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item53_iassd_box_errors as m53  # noqa: E402
import item60g2_box_terms as g2  # noqa: E402
from kitti_target_box_errors import SCORE_MIN, ious  # noqa: E402

W = '/home/koyama/data/wandb/'
O = '/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti/20260922_sourceonly/eval/epoch_20/val/'
# (row, seed): (job, result.pkl, recorded Car BEV / 3D moderate R40)
FILES = {
    ('25743', 0): (26265, O + 'control_no_accum_no_corr/result.pkl', (41.57, 22.58)),
    ('D0', 0): (34916, O + 'i51_D0_kitti/result.pkl', (66.11, 22.94)),
    ('D', 666): (34948, W + 'run-20261122_103056-i2ujs51r/files/eval/eval_with_train/epoch_10/val/result.pkl', (72.29, 22.73)),
    ('D', 667): (34949, W + 'run-20261122_103055-5wb9cdpk/files/eval/eval_with_train/epoch_10/val/result.pkl', (72.28, 25.89)),
    ('S', 666): (34907, W + 'run-20261122_032016-z0eiz7ow/files/eval/eval_with_train/epoch_30/val/result.pkl', (62.28, 41.26)),
    ('S', 667): (34917, W + 'run-20261122_033736-9xiozk4m/files/eval/eval_with_train/epoch_30/val/result.pkl', (62.87, 42.03)),
    ('ours', 666): (27566, W + 'run-20261006_223005-2tjw5vuv/files/eval/eval_with_train/epoch_20/val/result.pkl', (76.66, 48.25)),
    ('ours', 667): (28283, W + 'run-20261013_020612-3p3n9nu2/files/eval/eval_with_train/epoch_20/val/result.pkl', (76.63, 48.45)),
}
TOL = 0.05
# T05 item 125 amendment (21:22 JST, before any comparison): D0's file is 34916's own (its log prints this path; written at
# 07:09:34 inside the job); it scores 66.40 / 22.98 on CPU against the job's GPU print 66.11 / 22.94. It enters by identity.
IDENTITY = {('D0', 0): 'path printed by 34916 at 07:11:36, file written 07:09:34 inside the job; GPU print 66.1144 / 22.9403'}
SEEDS = (666, 667)
LOSS_MIN = 0.05
SINGLES = ('height', 'bottom', 'lw', 'centre', 'heading')
GROUPS = (('vertical', 'the vertical terms together account for the loss'),
          ('lhw', 'the size together accounts for the loss'))
NOT_HELD = 'the paired boxes do not hold the loss'
NO_SINGLE = 'no single term'
# released DTS N->K source recipe (secondiou_old_anchor_ros_rbrs.yaml): normalize_object_size SIZE_RES (dl, dw, dh), metres
SIZE_RES = (-0.75, -0.34, -0.2)
COMPARISONS = {'K1': [(('S', s), ('D', s)) for s in SEEDS], 'K2': [(('ours', s), ('D', s)) for s in SEEDS],
               'K3': [(('25743', 0), ('D0', 0))], 'K4': [(('D0', 0), ('D', s)) for s in SEEDS]}
WORDED = ('K1', 'K2', 'K3')
OUT = Path('/home/koyama/data/item125')


def reading1(per):
    """Reading 1 over the comparisons of one K (item 53's rule, item 125's words)."""
    if any(r is None for r in per):
        return 'not read'
    if any(r['loss'] < LOSS_MIN for r in per):
        return NOT_HELD
    tops = []
    for r in per:
        s = {c: r['S'][c] for c in SINGLES}
        c = max(s, key=s.get)
        tops.append(c if s[c] >= 0.5 else None)
    if tops[0] is not None and len(set(tops)) == 1:
        return '%s accounts for the loss' % tops[0]
    for c, word in GROUPS:
        if all(r['S'][c] >= 0.5 for r in per):
            return word
    return NO_SINGLE


def reading2(per):
    if any(r is None for r in per):
        return 'not read'
    out = {}
    for n in list(m53.SHIFT) + ['centre', 'heading']:
        rs = [r['directions'][n]['reading'] for r in per]
        out[n] = rs[0] if len(set(rs)) == 1 else 'seeds disagree (%s)' % ' / '.join(rs)
    return out


def metric_errors(pairs):
    """Median prediction - GT in metres: l, w, h, bottom (up +), BEV centre distance; camera boxes (x, y, z, l, h, w, ry)."""
    if not pairs:
        return None
    P = np.array([v[0] for v in pairs.values()])
    G = np.array([v[1] for v in pairs.values()])
    return {'dl': float(np.median(P[:, 3] - G[:, 3])), 'dw': float(np.median(P[:, 5] - G[:, 5])),
            'dh': float(np.median(P[:, 4] - G[:, 4])), 'bottom_up': float(np.median(-(P[:, 1] - G[:, 1]))),
            'centre': float(np.median(np.hypot(P[:, 0] - G[:, 0], P[:, 2] - G[:, 2]))), 'n': len(P)}


def with_size_offset(pairs, res=SIZE_RES):
    """3D-pass rate with (dl, dw, dh) = res added to every predicted l, w, h (bottom kept: y is the bottom, h grows up)."""
    if not pairs:
        return None
    ok = []
    for p, g in pairs.values():
        q = np.array(p, dtype=np.float64).copy()
        q[3] += res[0]; q[5] += res[1]; q[4] += res[2]
        ok.append(ious(q, g)[1] >= 0.7)
    return float(np.mean(ok))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', default=str(OUT / 'item125.json'))
    p.add_argument('--txt', default=str(OUT / 'item125_read.txt'))
    p.add_argument('--score_min', type=float, default=SCORE_MIN)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=''):
        print(s, flush=True)
        lines.append(s)

    import kitti_eval_cpu
    official = kitti_eval_cpu.load_official_eval()
    out = {'design': 'T05 item 125', 'score_min': args.score_min, 'gate': {}, 'rows': {}, 'paired': {}, 'readings': {}}
    say('== Gate: each file re-scored on CPU against its record (Car moderate R40, tolerance %.2f)' % TOL)
    ok = True
    for k, (job, path, rec) in FILES.items():
        n, ap = kitti_eval_cpu.evaluate(path, official=official)
        got = (ap['Car_bev/moderate_R40'], ap['Car_3d/moderate_R40'])
        within = all(abs(a - b) <= TOL for a, b in zip(got, rec))
        good = within or k in IDENTITY
        ok &= good
        out['gate']['%s_%d' % k] = {'job': job, 'path': path, 'recorded': rec, 'scored': got, 'frames': n, 'ok': good,
                                    'within_tolerance': within, 'identity': IDENTITY.get(k)}
        say('  %-5s %4s %5d  recorded %.2f / %.2f  scored %.4f / %.4f  %s' % (
            k[0], k[1] or '-', job, rec[0], rec[1], got[0], got[1],
            'ok' if within else ('by identity (amendment): %s' % IDENTITY[k] if k in IDENTITY else 'MISMATCH')))
    if not ok:
        say('GATE FAILED: nothing is read')
        json.dump(out, open(args.json, 'w'), indent=1, default=float)
        open(args.txt, 'w').write('\n'.join(lines) + '\n')
        sys.exit(1)

    infos = pickle.load(open(kitti_eval_cpu.INFOS, 'rb'))
    gts = {i['point_cloud']['lidar_idx']: g2.moderate_gt(i['annos'], official.clean_data) for i in infos}
    n_gt = sum(len(g[0]) for g in gts.values())
    pairs = {k: {q: m[:2] for q, m in g2.match(pickle.load(open(v[1], 'rb')), gts, args.score_min).items()}
             for k, v in FILES.items()}     # (pred, gt) per (frame, GT row), as item 60g''s in_bin hands them on

    say('\n-- per row: matched moderate Car GT, pass 3D>=0.7 as-is / counterfactuals, BEV IoU>=0.7; median errors (m)')
    for k, pr in pairs.items():
        sm = g2.summary(pr, n_gt)
        me = metric_errors(pr)
        so = with_size_offset(pr)
        bev = np.array([ious(p_, g_)[0] for p_, g_ in pr.values()]) if pr else np.zeros(0)
        near = int(np.sum(np.abs(bev - 0.7) < 0.01))
        out['rows']['%s_%d' % k] = {'summary': sm, 'metric': me, 'pass_with_released_size_offsets': so,
                                    'bev_iou_within_0.01_of_0.7': near}
        q = sm['pass_0.7']
        say('  %-5s %4s matched %4d (%.2f) pass %.3f | %s | bev>=0.7 %.3f | dl %+.2f dw %+.2f dh %+.2f bottom %+.3f '
            'centre %.2f | with SIZE_RES %.3f | BEV IoU 0.69-0.71: %d' % (
                k[0], k[1] or '-', sm['matched'], sm['matched_share'], q['as_is'],
                ' '.join('%s %.3f' % (c, q[c]) for c in m53.COUNTERFACTUALS), q['bev'],
                me['dl'], me['dw'], me['dh'], me['bottom_up'], me['centre'], so, near))

    for K, comps in COMPARISONS.items():
        say('\n-- %s' % K)
        per = []
        for a, b in comps:
            r = g2.paired(pairs[a], pairs[b])
            per.append(r)
            name = '%s_%d->%s_%d' % (a[0], a[1], b[0], b[1])
            out['paired'][name] = r
            if r is None:
                say('  %s: no shared GT' % name)
                continue
            say('  %s: n %d  pass %.3f -> %.3f (loss %+.3f)  S: %s' % (
                name, r['n'], r['pass_a']['as_is'], r['pass_b']['as_is'], r['loss'],
                ', '.join('%s %s' % (c, '-' if v is None else '%.2f' % v) for c, v in r['S'].items())))
            say('        directions: %s' % ', '.join('%s %s (%+.3f)' % (n, d['reading'], d.get('shift', d.get('growth')))
                                                    for n, d in r['directions'].items()))
        if K in WORDED:
            out['readings']['1_' + K] = reading1(per)
        out['readings']['2_' + K] = reading2(per)

    say('')
    for K in COMPARISONS:
        if K in WORDED:
            say('== Reading 1, %s: %s' % (K, out['readings']['1_' + K]))
        say('== Reading 2, %s: %s' % (K, out['readings']['2_' + K]))
    json.dump(out, open(args.json, 'w'), indent=1, default=float)
    open(args.txt, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
