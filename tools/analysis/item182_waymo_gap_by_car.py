"""Item 182 (experiments_md 20261003_05 §5 item 182): which Waymo cars hold the nuScenes->Waymo gap, and does the sensor explain them?

ANALYSIS ONLY: Waymo val labels are read to diagnose, never to choose a setting (memory/repo/uda_legality_rule.md). CPU, saved
predictions, no inference.

AP is split over the ground-truth cars. The credit of a car is the interpolated precision at the rank of the detection that
matched it (0 if none did), so the mean credit over all cars is the area under the interpolated precision-recall curve, and a
difference between two detectors is an exact sum over any partition of the cars. Matching: per frame, greedy by score, BEV IoU 0.7
(and 0.5), all Vehicle boxes, no range filter, as analysis/waymo_target_residual.py.

    python3 analysis/item182_waymo_gap_by_car.py OUT_DIR [--workers 6]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))

A = 'da-ieee-access/'
S2W, W2W = A + 'centerpoint-sourceonly-nuscenes2waymo/', A + 'centerpoint-sourceonly-waymo2waymo/'
PD = A + 'centerpoint-accum-procdepth-st3d-nuscenes2waymo/'
OLD = W2W + '20260922_sourceonly/eval/epoch_7/val/'
AN = 'da-ieee-access-analysis/item106/centerpoint-item106-'


def tag(base, ep, t):
    return base + '%s/eval/epoch_%d/%s/result.pkl' % (t, ep, t)


# detector -> {seed: path under ST3D/output}; `_A` = scored under AdaBN
ROWS = {
    'S': {666: S2W + '20261202_item84/eval/epoch_20/val/i84_n2w_none_25743/result.pkl',
          667: S2W + '20261202_item84/eval/epoch_20/val/i84_n2w_none_31818/result.pkl'},
    'S_A': {666: tag(S2W, 20, 'i84_n2w_ada_25743'), 667: tag(S2W, 20, 'i84_n2w_ada_31818')},
    'EQ': {666: tag(PD, 20, 'i143_w_eq_none_s666_41648'), 667: tag(PD, 20, 'i143_w_eq_none_s667_41649')},
    'EQ_A': {666: tag(PD, 20, 'i143_w_eq_target_s666_41648'), 667: tag(PD, 20, 'i143_w_eq_target_s667_41649')},
    'ACC': {666: tag(PD, 20, 'i101_T_s666_29354_none'), 667: tag(PD, 20, 'i101_T_s667_38469_none')},
    'ACC_A': {666: tag(PD, 20, 'i101_T_s666_29354_target'), 667: tag(PD, 20, 'i101_T_s667_38469_target')},
    'ST': {666: PD + '20261018_a4_stage3/eval/epoch_20/val/a4s3_ep20/result.pkl',
           667: PD + '20261214_item130_s667/eval/epoch_20/val/i130_s667_ep20/result.pkl'},
    'X': {666: AN + 'plgt-s666/item106_plgt_s666/eval/epoch_20/val/waymo_ep20/result.pkl'},
    'O_A': {666: tag(W2W, 7, 'i42a_W_O_s666_31624'), 667: tag(W2W, 7, 'i42a_W_O_s667_31811')},
    'P_A': {666: tag(W2W, 7, 'i42a_W_P_s666_27807'), 667: tag(W2W, 7, 'i42a_W_P_s667_27840')},
    'L_A': {666: tag(W2W, 7, 'i42a_W_L_s666_31823'), 667: tag(W2W, 7, 'i42a_W_L_s667_31824')},
    'C1_A': {666: tag(W2W, 7, 'i42a_W_C1_s666_27850'), 667: tag(W2W, 7, 'i42a_W_C1_s667_28278')},
    'C1': {666: OLD + 'item26_C1_27850/result.pkl', 667: OLD + 'item26_C1_28278/result.pkl'},
}
LOGGED = {('S_A', 666): 45.30, ('S_A', 667): 44.69, ('EQ', 666): 34.94, ('EQ', 667): 34.90, ('EQ_A', 666): 47.06, ('EQ_A', 667): 46.94,
          ('ACC', 666): 49.26, ('ACC', 667): 49.50, ('ACC_A', 666): 50.55, ('ACC_A', 667): 50.54, ('ST', 666): 53.90,
          ('X', 666): 62.35, ('O_A', 666): 65.76, ('O_A', 667): 65.85, ('P_A', 666): 57.81, ('P_A', 667): 60.17,
          ('L_A', 666): 60.50, ('L_A', 667): 60.51, ('C1_A', 666): 62.33, ('C1_A', 667): 62.15}
# (name, better, worse): gap = better - worse
GAPS = [('total', 'O_A', 'S_A'), ('sensor', 'O_A', 'P_A'), ('other', 'P_A', 'S_A'), ('scan', 'L_A', 'P_A'), ('density', 'O_A', 'C1_A'),
        ('accum', 'ACC_A', 'S_A'), ('left_teacher', 'O_A', 'ACC_A'), ('pseudo', 'ST', 'ACC'), ('left', 'O_A', 'ST'), ('labels', 'X', 'ST')]
BINS = {
    'range': ([0, 20, 35, 50, 1e9], ['0-20 m', '20-35 m', '35-50 m', '50+ m']),
    'points': ([0, 1, 10, 50, 200, 1e9], ['0', '1-9', '10-49', '50-199', '200+']),
    'length': ([0, 4.2, 4.8, 5.4, 6.5, 1e9], ['<4.2 m', '4.2-4.8', '4.8-5.4', '5.4-6.5', '6.5+ m']),
    'height': ([-1e9, -1.0, -0.4, 0.4, 1.0, 1e9], ['< -1.0 m', '-1.0..-0.4', '-0.4..0.4', '0.4..1.0', '> 1.0 m']),
    'neighbour': ([0, 3.5, 6, 12, 1e9], ['<3.5 m', '3.5-6', '6-12', '12+ m']),
    'aspect': ([0, 30, 60, 91], ['end-on', 'oblique', 'side-on']),
}


def interpolated_credit(scores, is_tp, n_gt):
    """Per detection: the interpolated precision at its rank if it is a true positive, else 0. sum / n_gt = area under the curve."""
    o = np.argsort(-scores, kind='stable'); t = is_tp[o].astype(np.float64)
    prec = np.cumsum(t) / np.arange(1, len(t) + 1)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    out = np.zeros(len(t)); out[o] = env * t
    return out


def ap_r40(scores, is_tp, n_gt):
    o = np.argsort(-scores, kind='stable'); t = is_tp[o].astype(np.float64); tp = np.cumsum(t)
    env = np.maximum.accumulate((tp / np.arange(1, len(t) + 1))[::-1])[::-1]
    need = np.ceil(np.linspace(0, 1, 41)[1:] * n_gt - 1e-9)
    idx = np.searchsorted(tp, need)
    return 100 * float(np.mean([env[i] if i < len(env) else 0.0 for i in idx]))


def attributes(boxes, npts):
    """One row per car: range, stored points, length, bottom height in the vehicle frame, distance to the nearest car, view aspect."""
    n = len(boxes); r = np.linalg.norm(boxes[:, :2], axis=1)
    near = np.full(n, 1e6)
    if n > 1:
        d = np.linalg.norm(boxes[:, None, :2] - boxes[None, :, :2], axis=2); np.fill_diagonal(d, 1e6); near = d.min(1)
    view = np.degrees(np.abs(np.arctan2(boxes[:, 1], boxes[:, 0]) - boxes[:, 6])) % 180
    view = np.minimum(view, 180 - view)
    return np.stack([r, npts, boxes[:, 3], boxes[:, 2] - boxes[:, 5] / 2, near, view], 1)


def one(job):
    import _init_path  # noqa: F401
    import torch
    torch.set_num_threads(1)
    import waymo_target_residual as W
    name, seed, path, gt_path = job
    z = np.load(gt_path, allow_pickle=True); gt, off = z['gt'].item(), z['off'].item()
    res = pickle.load(open(path, 'rb')); n_gt = int(z['n'])
    assert [r['frame_id'] for r in res] == list(gt), '%s: frames differ from the reference list' % path
    out = {}
    for thr in (0.7, 0.5):
        sc, tp, own = [], [], []
        for r in res:
            m = r['name'] == 'Car'; s = r['score'][m]
            dt_m, _ = W.greedy_match(gt[r['frame_id']], r['boxes_lidar'][m].astype(np.float32), s, thr)
            sc.append(s); tp.append(dt_m >= 0); own.append(np.where(dt_m >= 0, off[r['frame_id']] + dt_m, -1))
        sc, tp, own = map(np.concatenate, (sc, tp, own))
        c = interpolated_credit(sc, tp, n_gt); credit = np.zeros(n_gt, np.float32); credit[own[tp]] = c[tp]
        out[thr] = (credit, ap_r40(sc, tp, n_gt))
    print('%s s%d R40 %.2f (0.5: %.2f) area %.2f logged %s' % (name, seed, out[0.7][1], out[0.5][1], 100 * out[0.7][0].mean(),
                                                            LOGGED.get((name, seed))), flush=True)
    return name, seed, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    import multiprocessing as mp
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); base = TOOLS.parent / 'output'
    jobs = [(n, s, str(base / p)) for n, d in ROWS.items() for s, p in d.items()]
    missing = [p for _, _, p in jobs if not Path(p).exists()]
    assert not missing, 'missing predictions:\n' + '\n'.join(missing)
    import _init_path  # noqa: F401
    import waymo_target_residual as W
    gt_all = W.load_gt(); frames = [r['frame_id'] for r in pickle.load(open(jobs[0][2], 'rb'))]
    gt, off, att, n = {}, {}, [], 0
    for f in frames:
        g = gt_all[f]; gt[f] = g['boxes']; off[f] = n; n += len(g['boxes']); att.append(attributes(g['boxes'], g['npts']))
    att = np.concatenate(att); gt_path = str(out / 'gt.npz'); np.savez(gt_path, gt=gt, off=off, n=n)
    print('%d frames, %d cars' % (len(frames), n), flush=True); del gt_all
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=1) as pool:
        got = {(k, s): o for k, s, o in pool.imap_unordered(one, [j + (gt_path,) for j in jobs], chunksize=1)}
    np.savez_compressed(out / 'credits.npz', att=att, **{'%s_%d_%d' % (k, s, int(100 * t)): o[t][0] for (k, s), o in got.items() for t in o})
    rep = {'n': n, 'ap': {'%s_%d' % k: {str(t): o[t][1] for t in o} for k, o in got.items()}, 'gaps': {}}
    seeds = lambda x, y: [s for s in (666, 667) if (x, s) in got and (y, s) in got]  # noqa: E731
    cut = {k: np.digitize(att[:, i], e[1:-1]) for i, (k, (e, _)) in enumerate(BINS.items())}
    for t in (0.7, 0.5):
        print('\n# BEV IoU %.1f. Cell: contribution to the gap in AP points, mean of seeds (each seed)' % t)
        diff = {g: [100 * (got[x, s][t][0] - got[y, s][t][0]) for s in seeds(x, y)] for g, x, y in GAPS}
        print('| gap | total |\n|---|---|')
        for g, x, y in GAPS:
            print('| %s = %s - %s | %.2f (%s) |' % (g, x, y, np.mean([d.mean() for d in diff[g]]), ', '.join('%.2f' % d.mean() for d in diff[g])))
        views = [(k, cut[k], BINS[k][1]) for k in BINS]
        rl, pl = BINS['range'][1], BINS['points'][1]
        views.append(('range x points', cut['range'] * len(pl) + cut['points'], ['%s, %s' % (r, p) for r in rl for p in pl]))
        for k, c, lab in views:
            print('\n## %s\n| gap | %s |\n|%s' % (k, ' | '.join(lab), '---|' * (len(lab) + 1)))
            share = [(c == i).mean() for i in range(len(lab))]
            print('| share of cars | %s |' % ' | '.join('%.1f%%' % (100 * v) for v in share))
            for r in ('O_A', 'P_A', 'ACC_A', 'S_A', 'ST'):
                m = [np.mean([100 * got[r, s][t][0][c == i].mean() for s in (666, 667)]) if share[i] else float('nan') for i in range(len(lab))]
                print('| mean credit %s | %s |' % (r, ' | '.join('%.1f' % v for v in m)))
            for g, _, _ in GAPS:
                v = np.array([[d[c == i].sum() / n for i in range(len(lab))] for d in diff[g]])
                rep['gaps'].setdefault('%s_%.1f' % (g, t), {})[k] = v.tolist()
                print('| %s | %s |' % (g, ' | '.join('%.2f' % x for x in v.mean(0))))
    json.dump(rep, open(out / 'report.json', 'w'))


if __name__ == '__main__':
    main()
