"""Can the correlation between a detector's output and a separately trained segmentation model's output rank detectors on
an unlabelled target? (experiments_md episodes/20261212_01, definitions and readings fixed there before any value.)
Pandar64 -> PandarGT, stored predictions only, no model runs here.

Per point of PandarGT val (within 75 m, inside the 60 deg cone) and per class:
  D(t)  the point lies in a predicted box of the class with score >= t          S  the segmentation model calls it the class
  A     max over t of the mean over three range bins of corr(D(t), S); 0 where one of the two is constant. LABEL-FREE.
  C     label-free baseline: mean corr(D(0.3), D'(0.3)) with the candidates D' of the other trainings (same bins)
  E     label-free baseline: mean binary entropy of the stored scores of the class (lower is taken as better)
ANALYSIS, reads target labels: the AP the three are held against, A with the point annotations in place of S, and
kappa = corr(D,S) / (corr(D,Y) corr(S,Y)), 1 when the two tasks' errors are independent given the annotation Y.

    python3 analysis/pcseg_cross_task_select.py --out <dir> [--workers 8] [--max_frames N]      # CPU, <worktree>/tools
--max_frames is a quick check of the procedure: it prints no statistic and gives no reading.
"""
import argparse
import glob
import json
import os
import pickle
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

W = '/home/koyama/data/wandb/run-*-%s/files/eval/eval_with_train/epoch_%d/val/result.pkl'
O = '/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-pandaset-%s'
M = '/home/koyama/data/pcseg/mtl/sides/%s_s666/%s/result.pkl'
S2F = O % 'spin2flash'
CANDIDATES = [   # label, training run, result.pkl on PandarGT val
    ('ctl115_s666', 'u2i837pw', S2F + '/20261202_item84/eval/epoch_115/val/i84_pf_none_26389/result.pkl'),
    ('ctl115_s666+adabn', 'u2i837pw', S2F + '/i84_pf_ada_26389/eval/epoch_115/i84_pf_ada_26389/result.pkl'),
    ('ctl115_s666+adabn_cone', 'u2i837pw', S2F + '/i45_c26389_mask/eval/epoch_115/i45_c26389_mask/result.pkl'),
    ('ctl115_s667', '1v4pelr3', S2F + '/20261202_item84/eval/epoch_115/val/i84_pf_none_32124/result.pkl'),
    ('ctl115_s667+adabn', '1v4pelr3', S2F + '/i84_pf_ada_32124/eval/epoch_115/i84_pf_ada_32124/result.pkl'),
    ('ctl115_b', '7jdabg72', S2F + '/20261202_item84/eval/epoch_115/val/i84_pf_none_26533/result.pkl'),
    ('ctl115_b+adabn', '7jdabg72', S2F + '/i84_pf_ada_26533/eval/epoch_115/i84_pf_ada_26533/result.pkl'),
    ('global115', 'lpi8r9qk', '/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-global-pandaset-spin2flash/'
     '20260922_sourceonly/eval/epoch_115/val/recover_25782/result.pkl'),
] + [(label, run, W % (run, epoch)) for label, run, epoch in [
    ('ctl15_s666', 'qwbujvrh', 15), ('ctl15_s667', 'r65hpn4e', 15),
    ('accum15_s666', 'vjutu18e', 15), ('accum15_s667', 'oj1yf0mg', 15), ('accum15_cone', 'o0wrcnps', 15),
    ('accum15_learned', 'zzlv5y6a', 15), ('accum15_learnedobs', '6saz3big', 15),
    ('accum115_s666', 'otxal8b8', 115), ('accum115_s667', '78s0mgmi', 115), ('accum115_ln', '628btbbx', 115),
    ('gblobs15_s666', 'a6i0knl0', 15), ('gblobs15_s667', 'c5pfev4i', 15),
    ('gblobs_accum15_s666', 'oy44j9bv', 15), ('gblobs_accum15_s667', 'hpwg45d7', 15),
    ('gblobs115_s666', 'josevd7a', 115), ('gblobs115_s667', 'zzi04pz8', 115),
    ('ln115_s666', '7myu9sbe', 115), ('ln115_s667', 'hnqjphkd', 115), ('ln115_s667b', '0i7xjyhn', 115),
    ('gn115_s666', 'ynrhvnrt', 115)]
] + [(row + tag, run, M % (row, arm)) for row, run in [
    ('det_xyz', 'd4oyhy20'), ('det_map', 'k0773tm0'), ('joint_xyz', 'dqp8z9s4'), ('joint_map', 'xg327rfq')]
     for tag, arm in [('', 'target'), ('+adabn', 'target_adabn'), ('+adabn_cone', 'target_adabn_cone')]]
ORACLES = [      # trained on PandarGT labels: shown beside, never a candidate
    ('oracle_s666', 'tmjprck9', O % 'flash2flash' + '/20261017_b1/eval/epoch_115/val/b1oracle115/result.pkl'),
    ('oracle_s667', 'ac1rgzvw', O % 'flash2flash' + '/20261019_b1s667/eval/epoch_115/val/b1oracle115s667/result.pkl')]
PRED = '/home/koyama/data/pcseg/pred_gtval/'
PARTNERS = ('a4_s666', 'a4_s667', 'a4_s668', 'o64_s666', 'x64_s666', 'ogt_s666')
GROUPS = {'a4': (0, 1, 2), 'o64': (3,), 'x64': (4,), 'ogt': (5,)}        # 'a4' is the declared partner
PRIMARY = 'a4'
CLASSES = {'Car': ('car',), 'Pedestrian': ('pedestrian',), 'Cyclist': ('bicycle', 'motorcycle')}
READ = ('Car', 'Pedestrian')                                             # Cyclist is listed, not read
BINS = (0.0, 20.0, 40.0, 75.0)
GRID = np.arange(19) / 20.0                                              # 0, 0.05 ... 0.90
SAME_TASK_T = 0.3
RHO, REGRET, DRAWS = 0.7, 2.0, 2000
GT = '/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev1.pkl'
PART_B = '/home/koyama/data/pcseg/complementarity/ps2pf_20261210.json'   # the same frames, scored on 2026-12-11


def in_cone(points):
    """PandarGT's 60 deg cone for points, by the test fov_mask applies to the box centres."""
    return (points[:, 0] > 0) & (np.abs(np.arctan2(points[:, 1], points[:, 0])) < np.pi / 6)


def score_level(inside, scores):
    """inside (boxes, points) bool, scores (boxes,). Per point: how many thresholds of GRID the best covering box reaches,
    0 where no box covers it. D(GRID[k]) is level > k."""
    level = np.searchsorted(GRID, np.asarray(scores, np.float64), side='right').astype(np.uint8)
    if not len(level):
        return np.zeros(np.asarray(inside).shape[1], np.uint8)
    return (np.asarray(inside, bool) * level[:, None]).max(0)


def phi(n11, n1, n2, n):
    """Correlation of two binary variables from counts; 0 where one of them is constant."""
    n11, n1, n2, n = (np.asarray(x, np.float64) for x in (n11, n1, n2, n))
    v = n1 * (n - n1) * n2 * (n - n2)
    return np.where(v > 0, (n * n11 - n1 * n2) / np.sqrt(np.where(v > 0, v, 1.0)), 0.0)


def phi_by_threshold(h):
    """h (..., levels, 2): points by score level and by the other variable. Returns (..., thresholds)."""
    above = np.flip(np.cumsum(np.flip(h, -2), -2), -2)[..., 1:, :]       # level > k, k = 0 ...
    total = h.sum(-2)[..., None, :]
    return phi(above[..., 1], above.sum(-1), total[..., 1], total.sum(-1))


def statistic(h):
    """h (..., bins, levels, 2). (the maximum over thresholds of the mean over bins, the threshold's index)"""
    m = phi_by_threshold(h).mean(-2)
    return m.max(-1), m.argmax(-1)


def kappa(h, k):
    """h (bins, levels, 2, 2): points by level, S and annotation Y. At threshold index k, per bin: corr(D,S), corr(D,Y),
    corr(S,Y) and corr(D,S) / (corr(D,Y) corr(S,Y))."""
    ds, dy = phi_by_threshold(h.sum(-1))[..., k], phi_by_threshold(h.sum(-2))[..., k]
    t = h.sum(-3)
    sy = phi(t[..., 1, 1], t[..., 1, :].sum(-1), t[..., 1].sum(-1), t.sum((-1, -2)))
    d = dy * sy
    return ds, dy, sy, np.where(d > 0, ds / np.where(d > 0, d, 1.0), np.nan)


def entropy(scores):
    p = np.clip(np.asarray(scores, np.float64), 1e-6, 1 - 1e-6)
    return float((-p * np.log(p) - (1 - p) * np.log(1 - p)).mean()) if len(p) else float('nan')


def spearman(a, b):
    from scipy.stats import rankdata
    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def regret(criterion, ap):
    return float(np.max(ap) - np.asarray(ap)[int(np.argmax(criterion))])


def verdict(rho, r):
    return {(True, True): 'selects', (True, False): 'ranks, but the pick is more than 2 AP below the best',
            (False, True): 'the pick is within 2 AP, but the ranking is weak',
            (False, False): 'does not select'}[rho >= RHO, r <= REGRET]


def pairs_right(criterion, ap, lo, hi):
    """Of the pairs whose APs differ by lo <= gap < hi, how many the criterion orders as the AP does."""
    c, ap = np.asarray(criterion, float), np.asarray(ap, float)
    i, j = np.triu_indices(len(ap), 1)
    gap = np.abs(ap[i] - ap[j])
    use = (gap >= lo) & (gap < hi)
    right = (c[i] - c[j]) * (ap[i] - ap[j]) > 0
    return int((right & use).sum()), int(use.sum())


def rho_difference(a, b, ap, runs, draws=DRAWS, seed=0):
    """5th / 50th / 95th percentile of rho(a) - rho(b), trainings drawn with replacement, all candidates of a training
    together."""
    a, b, ap, runs = (np.asarray(x) for x in (a, b, ap, runs))
    names = sorted(set(runs.tolist()))
    of = [np.flatnonzero(runs == n) for n in names]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(draws):
        i = np.concatenate([of[k] for k in rng.integers(0, len(names), len(names))])
        d.append(spearman(a[i], ap[i]) - spearman(b[i], ap[i]))
    return [float(x) for x in np.percentile(d, (5, 50, 95))]


def same_task(n11, n1, n, runs):
    """n11 (candidates, candidates, bins), n1 (candidates, bins), n (bins). Mean over the candidates of OTHER trainings of
    the correlation averaged over bins."""
    c = phi(n11, n1[:, None], n1[None], n).mean(-1)
    other = np.asarray(runs)[:, None] != np.asarray(runs)[None]
    return (c * other).sum(1) / other.sum(1)


def resolve(pattern):
    found = glob.glob(pattern)
    if len(found) != 1:
        raise RuntimeError('%d files for %s' % (len(found), pattern))
    return found[0]


G = {}                   # shared with the forked workers


def one_sequence(seq):
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from pcseg.pandaset_seg import load_poses, read_frame
    from pcseg_dump_predictions import frame_file
    K, nb, nl = len(G['dets']), len(BINS) - 1, len(GRID) + 1
    hist = np.zeros((K, len(CLASSES), len(PARTNERS), nb, nl, 2, 3), np.int64)
    n11, n1, n = np.zeros((len(CLASSES), K, K, nb), np.int64), np.zeros((len(CLASSES), K, nb), np.int64), np.zeros(nb, np.int64)
    poses = load_poses(G['root'], seq)
    for pos, frame in G['frames'][seq]:
        pts, raw, _ = read_frame(G['root'], seq, frame, 1, poses[frame])
        seg = []
        for p in PARTNERS:
            x = np.load(os.path.join(PRED, p, frame_file('%s/%02d' % (seq, frame)))).astype(np.int64)
            if len(x) != len(pts):
                raise ValueError('%s %s/%02d: %d predictions for %d points' % (p, seq, frame, len(x), len(pts)))
            seg.append(x)
        r = np.hypot(pts[:, 0], pts[:, 1])
        use = in_cone(pts) & (r < BINS[-1])
        xyz, b = pts[use, :3], np.digitize(r[use], BINS[1:-1])
        truth, seg = G['cmap'](raw)[use], [x[use] for x in seg]
        n += np.bincount(b, minlength=nb)
        for c, ids in enumerate(G['ids']):
            y = np.where(truth < 0, 2, np.isin(truth, ids)).astype(np.int64)
            s = [np.isin(x, ids).astype(np.int64) for x in seg]
            levels = np.zeros((K, len(xyz)), np.uint8)
            for k, dets in enumerate(G['dets']):
                m = dets[pos]['name'] == list(CLASSES)[c]
                if m.any() and len(xyz):
                    boxes = dets[pos]['boxes_lidar'][m][:, :7].astype(np.float32)
                    levels[k] = score_level(np.asarray(points_in_boxes_cpu(xyz, boxes)), dets[pos]['score'][m])
                code = (b * nl + levels[k]) * 6 + y
                for q, sq in enumerate(s):
                    hist[k, c, q] += np.bincount(code + 3 * sq, minlength=nb * nl * 6).reshape(nb, nl, 2, 3)
            on = levels > int(np.flatnonzero(GRID == SAME_TASK_T)[0])
            for j in range(nb):
                d = on[:, b == j].astype(np.float32)
                n11[c, :, :, j] += np.rint(d @ d.T).astype(np.int64)
                n1[c, :, j] += d.sum(1).astype(np.int64)
    return seq, hist, n11, n1, n


def one_ap(job):
    import pandaset_eval_protocols as P
    k, cls = job
    return k, cls, [float(x) for x in P.score(G['gts'], G['dets'][k], True, 'rule_A', G['official'], cls)]


def one_entropy(dets, cls):
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    s = []
    for d in dets:
        b = d['boxes_lidar']
        if len(b):
            s.append(d['score'][(d['name'] == cls) & (np.hypot(b[:, 0], b[:, 1]) <= BINS[-1]) & fov_mask(b, 60.0, 0.0)])
    return entropy(np.concatenate(s) if s else [])


def read_class(c, cls, hist, gram, ap, ent, runs, n_cand):
    """Everything of one class. hist (entries, partners, bins, levels, S, Y) summed over the sequences."""
    out = {'ap_bev': [a[0] for a in ap], 'ap_3d': [a[1] for a in ap], 'criteria': {}, 'kappa': {}}
    free = hist.sum(-1)                                                  # over Y: the annotations are not used
    per = np.stack([statistic(free[:, q])[0] for q in range(len(PARTNERS))], 1)
    tau = np.stack([statistic(free[:, q])[1] for q in range(len(PARTNERS))], 1)
    crit = {'A/' + g: per[:, list(q)].mean(1) for g, q in GROUPS.items()}
    crit['A_pooled/' + PRIMARY] = np.mean([statistic(free[:, q].sum(1, keepdims=True))[0] for q in GROUPS[PRIMARY]], 0)
    crit['E'] = -np.where(np.isnan(ent), np.inf, ent)                    # no box of the class: the worst
    crit['C'] = same_task(*gram, runs[:n_cand])
    lab = hist[..., :2]                                                  # annotated points only
    crit['A_Y'] = statistic(lab[:, 0].sum(-2))[0]
    out['threshold'] = {p: [float(GRID[t]) for t in tau[:, q]] for q, p in enumerate(PARTNERS)}
    bev = np.asarray(out['ap_bev'][:n_cand])
    for name, v in crit.items():
        v = np.asarray(v, float)
        out['criteria'][name] = {'value': v.tolist(), 'rho': spearman(v[:n_cand], bev), 'regret': regret(v[:n_cand], bev),
                                 'pick': int(np.argmax(v[:n_cand])),
                                 'rho_3d': spearman(v[:n_cand], out['ap_3d'][:n_cand]),
                                 'pairs_2_5': pairs_right(v[:n_cand], bev, 2, 5), 'pairs_5': pairs_right(v[:n_cand], bev, 5, 1e9)}
    for g, qs in GROUPS.items():
        k = np.array([[kappa(lab[i, q], tau[i, q]) for q in qs] for i in range(len(lab))]).mean(1)    # entry, 4, bin
        out['kappa'][g] = {w: k[:, j].tolist() for j, w in enumerate(('corr_DS', 'corr_DY', 'corr_SY', 'kappa'))}
    main = crit['A/' + PRIMARY][:n_cand]
    out['against'] = {x: rho_difference(main, crit[x][:n_cand], bev, runs[:n_cand]) for x in ('E', 'C')}
    a = out['criteria']['A/' + PRIMARY]
    out['reading'] = {'verdict': verdict(a['rho'], a['regret']) if cls in READ else 'not read',
                      'better_than': {x: v[0] > 0 for x, v in out['against'].items()},
                      'point_overlap_reads_ap': out['criteria']['A_Y']['rho'] >= RHO}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max_frames', type=int, default=None)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.chdir(TOOLS)
    import logging
    import multiprocessing
    import pandaset_eval_protocols as P
    import train_seg
    from easydict import EasyDict
    from kitti_eval_cpu import load_official_eval
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    from pcseg.class_map import build_class_map
    from pcseg.pandaset_seg import has_semseg

    cands = [c for c in CANDIDATES if glob.glob(c[2])] if a.max_frames else CANDIDATES     # the last row may still train
    entries = [(label, run, resolve(p)) for label, run, p in cands + ORACLES]
    n_cand, runs = len(cands), [r for _, r, _ in entries]
    if len({e[0] for e in entries}) != len(entries) or len({e[2] for e in entries}) != len(entries):
        raise RuntimeError('an entry is listed twice')
    scfg = train_seg.load_cfg('cfgs/pcseg/spunet-pandasetgt.yaml')
    G['cmap'], G['root'] = build_class_map(scfg.DATA.CLASS_MAP), scfg.DATA.ROOT
    G['ids'] = [[G['cmap'].names.index(x) for x in v] for v in CLASSES.values()]
    cfg = EasyDict()
    cfg_from_yaml_file('cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml', cfg)
    cfg.DATA_CONFIG_TAR.LIDAR_DEVICE = 1
    log = logging.getLogger('cross_task')
    log.addHandler(logging.NullHandler())
    infos = PandasetDataset(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, training=False,
                            logger=log).pandaset_infos
    gts = pickle.load(open(GT, 'rb'))
    seq_of = [str(i['sequence']).zfill(3) for i in infos]
    use = [i for i in range(len(infos)) if has_semseg(G['root'], seq_of[i])]
    if a.max_frames:
        use = use[::max(1, len(use) // a.max_frames)][:a.max_frames]
    G['frames'] = {}
    for pos, i in enumerate(use):
        if gts[i]['frame_idx'] != infos[i]['frame_idx']:
            raise ValueError('GT cache and infos out of order at %d' % i)
        G['frames'].setdefault(seq_of[i], []).append((pos, int(infos[i]['frame_idx'])))
    G['gts'], G['official'], G['dets'] = [gts[i] for i in use], load_official_eval(), []
    for label, _, path in entries:
        d = pickle.load(open(path, 'rb'))
        if len(d) != len(gts) or any(d[i]['frame_id'] != gts[i]['frame_idx'] for i in use):
            raise ValueError('%s: the predictions are not PandarGT val in order' % label)
        G['dets'].append([{q: np.asarray(d[i][q]) for q in ('boxes_lidar', 'name', 'score')} | {'frame_id': d[i]['frame_id']}
                          for i in use])
    names = {str(n) for d in G['dets'] for f in d for n in f['name']}
    if not names <= set(CLASSES):
        raise ValueError('class names %s' % names)
    print('%d candidates of %d trainings, %d oracles, %d frames of %d sequences'
          % (n_cand, len(set(runs[:n_cand])), len(ORACLES), len(use), len(G['frames'])), flush=True)

    os.makedirs(a.out, exist_ok=True)
    with multiprocessing.get_context('fork').Pool(a.workers) as pool:
        parts = sorted(pool.imap_unordered(one_sequence, sorted(G['frames'])), key=lambda x: x[0])
        print('points counted', flush=True)
        aps = {(k, c): v for k, c, v in pool.imap_unordered(one_ap, [(k, c) for k in range(len(entries)) for c in CLASSES])}
    hist, n11, n1, n = (sum(p[j] for p in parts) for j in range(1, 5))
    if not (hist.sum((3, 4, 5, 6)) == n.sum()).all():
        raise RuntimeError('points lost in the histogram')
    out = {'frames': len(use), 'sequences': [p[0] for p in parts], 'points_per_bin': n.tolist(), 'bins': BINS,
           'grid': GRID.tolist(), 'partners': PARTNERS, 'candidates': n_cand,
           'entries': [{'label': e[0], 'run': e[1], 'pkl': e[2]} for e in entries], 'classes': {}}
    np.savez_compressed(os.path.join(a.out, 'hist.npz'), hist=np.stack([p[1] for p in parts]), n11=n11, n1=n1, n=n)
    if a.max_frames:
        print('quick check passed: no statistic is printed and nothing is read')
        return
    ref = json.load(open(PART_B))['rows']
    off = {(r, c): abs(aps[k, c][0] - ref[r][c]['ap'][0]) for r, k in (('s666', 0), ('s667', 3)) for c in READ}
    if max(off.values()) > 1e-6:
        raise RuntimeError('the AP does not reproduce part B of 20261210_01: %s' % off)
    for c, cls in enumerate(CLASSES):
        ent = [one_entropy(d, cls) for d in G['dets']]
        # the pool of C is the candidates; the oracles are compared with the same pool
        gram = (n11[c][:n_cand, :n_cand], n1[c][:n_cand], n)
        out['classes'][cls] = read_class(c, cls, hist[:, c], gram, [aps[k, cls] for k in range(len(entries))], ent, runs,
                                         n_cand)
    json.dump(out, open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    for cls, v in out['classes'].items():
        print('\n%s  %s' % (cls, json.dumps(v['reading'])))
        for name, x in v['criteria'].items():
            print('  %-12s rho %.3f (3D %.3f)  regret %.2f  pick %-24s pairs 2-5 AP %d/%d, >=5 AP %d/%d'
                  % (name, x['rho'], x['rho_3d'], x['regret'], entries[x['pick']][0], *x['pairs_2_5'], *x['pairs_5']))
        print('  rho(A) - rho(E) %s, rho(A) - rho(C) %s' % tuple(np.round(v['against'][x], 3).tolist() for x in ('E', 'C')))


if __name__ == '__main__':
    main()
