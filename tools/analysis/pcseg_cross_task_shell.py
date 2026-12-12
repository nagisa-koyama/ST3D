"""Does the agreement between a detector's box SURFACES and a segmentation model's points rank detectors on an unlabelled
target, where point overlap (pcseg_cross_task_select.py) could not? (experiments_md episodes/20261212_02, definitions and
readings fixed there before any value.) Stored predictions only, no model runs here.

Per point (within 75 m, inside PandarGT's 60 deg cone, frames with point labels) and per class:
  D_e(t)  the point lies within e of the surface of a predicted box of the class with score >= t, inside or outside
  S       the segmentation partner calls the point the class
  B       max over t of the mean over the three range bins of corr(D_e(t), S); 0 where one of the two is constant.
          LABEL-FREE. e = half the sideways shift that alone takes a box of the class's mean SOURCE width to the class's
          IoU threshold.
  A, C, E as in pcseg_cross_task_select.py; C_e is C with D_e(0.3) in place of D(0.3).
ANALYSIS, reads target labels: the AP; B_Y, with Y_e (within e of the surface of an annotated box) in place of S; kappa_B.

    python3 analysis/pcseg_cross_task_shell.py --pair pf2ps --out <dir> [--workers 8] [--max_frames N]   # the test
    python3 analysis/pcseg_cross_task_shell.py --pair ps2pf --out <dir>    # the pair B was conceived on: shown, not read
--max_frames is a quick check of the procedure (the reference APs and the box points): it prints no statistic and gives
no reading. The statistic uses the val frames with point labels; the AP uses the frames of the pair's AP reference
(P_f->P_s: all val frames, as item 79; P_s->P_f: the labelled frames, as part B). CPU, <worktree>/tools.
"""
import argparse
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

import pcseg_cross_task_select as V  # noqa: E402

CLASSES = V.CLASSES
READ = V.READ
WIDTH = {'Car': 1.931, 'Pedestrian': 0.818, 'Cyclist': 0.753}  # m, mean of the source train boxes (dbinfos; Cyclist =
IOU = {'Car': 0.7, 'Pedestrian': 0.5, 'Cyclist': 0.5}         # Bicycle and Motorcycle weighted by count)
FINE = (2.0, 10.0)           # AP gaps of the pairs read for fine differences; >= 10 are collapses, reported only
SHARE = 0.8
MIN_PAIRS, MIN_TRAININGS = 10, 3
MIN_SIDE = 5                 # gain or loss pairs inside one training: fewer are not read
MATCH = 0.99                 # share of annotated boxes (>= 5 points) whose point count the read points must repeat


def eps_of(width, iou):
    """Half the sideways shift s with (w - s) / (w + s) = iou."""
    return 0.5 * width * (1.0 - iou) / (1.0 + iou)


EPS = {c: eps_of(WIDTH[c], IOU[c]) for c in CLASSES}

X = '/home/koyama/code/ST3D/output/'
_B1 = X + 'da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep/%s/eval/epoch_115/%s/result.pkl'
_CC = X + 'da-ieee-access-b1/centerpoint-conecorr-pandaset-flash2spin-115ep/%s/eval/epoch_115/%s/result.pkl'
_I80 = X + 'da-ieee-access-analysis/item80/centerpoint-item80-flash2spin-bncone/%s/eval/epoch_115/%s/result.pkl'
_I74 = X + 'da-ieee-access-analysis/item74/centerpoint-item74-flash2spin-%s/%s/eval/epoch_115/val/%s/result.pkl'
PF2PS = (
    [('ctl_%s+%s' % (s, a), r, _B1 % (('i79_%s_%s' % (a, s),) * 2))
     for s, r in (('s666', 'tmjprck9'), ('s667', 'ac1rgzvw')) for a in ('none', 'plain', 'mask', 'crop')]
    + [('thin_%s+%s' % (j, a), r, _CC % (('i107_f2s_%s_%s' % (a, j),) * 2))
       for j, r in (('29330', 'yo9528we'), ('29701', '4aaa6520')) for a in ('none', 'plain', 'mask', 'crop')]
    + [('bncone_%s+%s' % (s, a), r, _I80 % (('i80_%s_%s' % (a, s),) * 2))
       for s, r in (('s666', '7r91znvp'), ('s667', 'klraxb7u')) for a in ('none', 'plain', 'cone', 'conecrop')]
    + [('ln_s666', 'ln_s666', _I74 % ('ln', '20261129_item74b', 'i74b_pf2ps_LN_s666')),
       ('ln_s667', 'ln_s667', _I74 % ('ln', '20261208_item114', 'i114_pf2ps_LN_s667')),
       ('gn_cone_s666', 'gn_cone_s666', _I74 % ('gncone', '20261129_item74b', 'i74b_pf2ps_GN_s666')),
       ('fln_cone_s666', 'fln_cone_s666', _I74 % ('flncone', '20261129_item74c', 'i74c_pf2ps_fLN_s666')),
       ('xint15_plain', 'xint15_plain', X + 'da-ieee-access-intensity/centerpoint-xi-flash2spin/20261004_xint/eval/'
        'epoch_15/val/xint_B/result.pkl'),
       ('xint15_rings', 'xint15_rings', X + 'da-ieee-access-intensity/centerpoint-xi-flash2spin-calrings/20261004_xint/'
        'eval/epoch_15/val/xint_Crings/result.pkl'),
       ('xint15_global', 'xint15_global', X + 'da-ieee-access-intensity/centerpoint-xi-flash2spin-calglobal/'
        '20261004_xint/eval/epoch_15/val/xint_Cglobal/result.pkl'),
       ('accum_cone115', 'accum_cone115', X + 'da-ieee-access/centerpoint-accum-global-pandaset-flash2spin-incone/'
        '20261001_pandaset/eval/epoch_115/val/s4accum_cone/result.pkl'),
       ('accum_global115', 'accum_global115', X + 'da-ieee-access/centerpoint-accum-global-pandaset-flash2spin/'
        '20260923_psaccum_w16_staged/eval/epoch_115/val/recover_25827_ep115/result.pkl'),
       ('accum100', 'accum100', X + 'da-ieee-access/centerpoint-accum-pandaset-flash2spin/20260928_ps_flash2spin_accum/'
        'eval/epoch_100/val/rescore_ep100_26397/result.pkl')])
PAIRS = {
    'pf2ps': dict(candidates=PF2PS, device=0, pred='/home/koyama/data/pcseg/pred_p64val/',
                  partners=('ogt_s666', 'ogt_s667', 'ogt_s668', 'xgt_s666', 'o64_s666'),
                  groups={'ogt': (0, 1, 2), 'xgt': (3,), 'o64': (4,)}, primary='ogt', target_trained='o64',
                  seg_cfg='cfgs/pcseg/spunet-pandaset64.yaml',
                  # item 79 (/home/koyama/data/item79/item79_readings.json), two decimals
                  reference={('ctl_s666+none', 'Car'): 79.66, ('ctl_s667+crop', 'Car'): 80.74,
                             ('ctl_s666+none', 'Pedestrian'): 45.94}, tolerance=0.006,
                  ref_frames='all'),                      # item 79 scored all 1,600 val frames
    'ps2pf': dict(candidates=V.CANDIDATES, device=1, pred=V.PRED, partners=V.PARTNERS, groups=V.GROUPS,
                  primary=V.PRIMARY, target_trained='ogt', seg_cfg='cfgs/pcseg/spunet-pandasetgt.yaml',
                  reference='part B', tolerance=1e-6,
                  ref_frames='labelled'),                 # part B (20261212_01) scored the 1,200 labelled frames
}
GT = '/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev%d.pkl'
DET_CFG = 'cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml'    # its val infos, read with the pair's device


def surface_distance(q, half):
    """q (n, 3) in the box frame, half (3,) half sizes. Signed distance to the box surface, negative inside."""
    a = np.abs(q) - half
    m = a.max(1)
    return np.where(m > 0, np.linalg.norm(np.maximum(a, 0.0), axis=1), m)


def to_box_frame(xyz, box):
    d = xyz - box[:3]
    c, s = np.cos(box[6]), np.sin(box[6])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)


def shell_level(xyz, tree, boxes, levels, eps):
    """Per point the highest level among the boxes whose surface lies within eps of it (0: none). boxes (m, 7)
    [x, y, z, dx, dy, dz, heading] with z the centre, levels (m,) uint8, tree a cKDTree over xyz."""
    out = np.zeros(len(xyz), np.uint8)
    for box, lv in zip(np.asarray(boxes, np.float64), levels):
        if lv == 0:
            continue
        half = box[3:6] / 2.0
        idx = np.asarray(tree.query_ball_point(box[:3], float(np.linalg.norm(half + eps))), np.int64)
        if not len(idx):
            continue
        on = idx[np.abs(surface_distance(to_box_frame(xyz[idx], box), half)) <= eps]
        out[on] = np.maximum(out[on], lv)
    return out


def score_levels(scores):
    return np.searchsorted(V.GRID, np.asarray(scores, np.float64), side='right').astype(np.uint8)


def unadapted(label):
    return '+' not in label or label.endswith('+none')


def fine_share(crit, ap, idx=None, lo=FINE[0], hi=FINE[1]):
    """Of the pairs with lo <= |AP gap| < hi among the candidates idx (repeats allowed), the share the criterion orders as
    the AP does, and the number of pairs."""
    idx = np.arange(len(ap)) if idx is None else np.asarray(idx)
    c, a = np.asarray(crit, float)[idx], np.asarray(ap, float)[idx]
    i, j = np.triu_indices(len(a), 1)
    gap = np.abs(a[i] - a[j])
    use = (gap >= lo) & (gap < hi)
    right = ((c[i] - c[j]) * (a[i] - a[j]) > 0) & use
    return (float(right.sum() / use.sum()) if use.any() else float('nan')), int(use.sum())


def fine_trainings(ap, runs, lo=FINE[0], hi=FINE[1]):
    a, runs = np.asarray(ap, float), np.asarray(runs)
    i, j = np.triu_indices(len(a), 1)
    use = (np.abs(a[i] - a[j]) >= lo) & (np.abs(a[i] - a[j]) < hi)
    return len(set(runs[i[use]].tolist()) | set(runs[j[use]].tolist()))


def share_difference(a, b, ap, runs, draws=V.DRAWS, seed=0):
    """5th / 50th / 95th percentile of fine_share(a) - fine_share(b), whole trainings drawn with replacement."""
    runs = np.asarray(runs)
    names = sorted(set(runs.tolist()))
    of = [np.flatnonzero(runs == n) for n in names]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(draws):
        i = np.concatenate([of[k] for k in rng.integers(0, len(names), len(names))])
        x, y = fine_share(a, ap, i)[0], fine_share(b, ap, i)[0]
        if not (np.isnan(x) or np.isnan(y)):
            d.append(x - y)
    return [float(x) for x in np.percentile(d, (5, 50, 95))] if d else [float('nan')] * 3


def inside_training(crit, ap, labels, runs, bar=FINE[0]):
    """Pairs (unadapted, other) of one training: 'gain' where the other is better by >= bar, 'loss' where the unadapted is.
    Returns {side: [right, pairs]}."""
    out = {'gain': [0, 0], 'loss': [0, 0]}
    for i, li in enumerate(labels):
        if not unadapted(li):
            continue
        for j, lj in enumerate(labels):
            if j == i or runs[j] != runs[i]:
                continue
            g = ap[j] - ap[i]
            side = 'gain' if g >= bar else 'loss' if g <= -bar else None
            if side:
                out[side][1] += 1
                out[side][0] += int((crit[j] - crit[i]) * g > 0)
    return out


def fine_verdict(share, n_pairs, n_trainings, others):
    """others: name -> (share of that criterion, bootstrap 5th percentile of the difference)."""
    if n_pairs < MIN_PAIRS or n_trainings < MIN_TRAININGS:
        return 'not readable'
    beats = all(share > s and p5 > 0 for s, p5 in others.values())
    if share >= SHARE and beats:
        return 'reads fine differences'
    return 'does not read fine differences'


def frame_sets(seq_of, labelled, ref_frames, max_frames=None):
    """Val frame indices of the statistic (sequences with point labels) and of the AP (those of the AP reference).
    39735 scored the AP on the labelled frames only and missed item 79 by 2.5 AP (item 79 scored all val frames)."""
    if ref_frames not in ('all', 'labelled'):
        raise ValueError('ref_frames %r' % ref_frames)
    use = [i for i, s in enumerate(seq_of) if labelled(s)]
    ap_use = list(range(len(seq_of))) if ref_frames == 'all' else list(use)
    if max_frames:
        use = use[::max(1, len(use) // max_frames)][:max_frames]
    return use, ap_use


G = {}                   # shared with the forked workers


def one_sequence(seq):
    from scipy.spatial import cKDTree
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from pcseg.pandaset_seg import load_poses, read_frame
    from pcseg_dump_predictions import frame_file
    P = G['P']
    K, C, Q, nb, nl = len(G['dets']), len(CLASSES), len(G['partners']), len(V.BINS) - 1, len(V.GRID) + 1
    h_in = np.zeros((K, C, Q, nb, nl, 2), np.int64)
    h_sh = np.zeros((K, C, Q, nb, nl, 2, 2), np.int64)
    g_in = [np.zeros((C, K, K, nb), np.int64), np.zeros((C, K, nb), np.int64)]
    g_sh = [np.zeros((C, K, K, nb), np.int64), np.zeros((C, K, nb), np.int64)]
    n = np.zeros(nb, np.int64)
    match = np.zeros(2, np.int64)
    t = int(np.flatnonzero(V.GRID == V.SAME_TASK_T)[0])
    poses = load_poses(G['root'], seq)
    for pos, frame in G['frames'][seq]:
        pts, _, _ = read_frame(G['root'], seq, frame, G['device'], poses[frame])
        gt = G['gts'][pos]
        gb = np.asarray(gt['gt_boxes'])[:, :7].astype(np.float32)
        if len(gb):
            cnt = np.asarray(points_in_boxes_cpu(pts[:, :3].astype(np.float32), gb)).sum(1)
            m = np.asarray(gt['n_pts']) >= 5
            match += [int((cnt[m] == np.asarray(gt['n_pts'])[m]).sum()), int(m.sum())]
        seg = []
        for p in G['partners']:
            x = np.load(os.path.join(G['pred'], p, frame_file('%s/%02d' % (seq, frame)))).astype(np.int64)
            if len(x) != len(pts):
                raise ValueError('%s %s/%02d: %d predictions for %d points' % (p, seq, frame, len(x), len(pts)))
            seg.append(x)
        r = np.hypot(pts[:, 0], pts[:, 1])
        use = V.in_cone(pts) & (r < V.BINS[-1])
        xyz, b = pts[use, :3].astype(np.float64), np.digitize(r[use], V.BINS[1:-1])
        seg = [x[use] for x in seg]
        n += np.bincount(b, minlength=nb)
        if not len(xyz):
            continue
        tree = cKDTree(xyz)
        for c, cls in enumerate(CLASSES):
            s = [np.isin(x, G['ids'][c]).astype(np.int64) for x in seg]
            gm = np.array([P.MAP.get(str(x)) == cls for x in gt['gt_names']], bool)
            y = (shell_level(xyz, tree, gb[gm], np.ones(int(gm.sum()), np.uint8), EPS[cls]) > 0).astype(np.int64)
            lin, lsh = np.zeros((K, len(xyz)), np.uint8), np.zeros((K, len(xyz)), np.uint8)
            for k, dets in enumerate(G['dets']):
                m = dets[pos]['name'] == cls
                if not m.any():
                    continue
                boxes, lv = dets[pos]['boxes_lidar'][m][:, :7], score_levels(dets[pos]['score'][m])
                lin[k] = V.score_level(np.asarray(points_in_boxes_cpu(xyz.astype(np.float32), boxes.astype(np.float32))),
                                       dets[pos]['score'][m])
                lsh[k] = shell_level(xyz, tree, boxes, lv, EPS[cls])
            for k in range(K):
                ci, cs = b * nl + lin[k], b * nl + lsh[k]
                for q, sq in enumerate(s):
                    h_in[k, c, q] += np.bincount(ci * 2 + sq, minlength=nb * nl * 2).reshape(nb, nl, 2)
                    h_sh[k, c, q] += np.bincount((cs * 2 + sq) * 2 + y, minlength=nb * nl * 4).reshape(nb, nl, 2, 2)
            for lv_, g in ((lin, g_in), (lsh, g_sh)):
                on = lv_ > t
                for j in range(nb):
                    d = on[:, b == j].astype(np.float32)
                    g[0][c, :, :, j] += np.rint(d @ d.T).astype(np.int64)
                    g[1][c, :, j] += d.sum(1).astype(np.int64)
    return seq, h_in, h_sh, g_in, g_sh, n, match


def one_ap(job):
    k, cls = job
    return k, cls, [float(x) for x in G['P'].score(G['gts_ap'], G['dets_ap'][k], True, 'rule_A', G['official'], cls)]


def criterion_summary(v, ap, ap3d, runs, labels):
    v = np.asarray(v, float)
    share, pairs = fine_share(v, ap)
    return {'value': v.tolist(), 'rho': V.spearman(v, ap), 'rho_3d': V.spearman(v, ap3d), 'regret': V.regret(v, ap),
            'pick': int(np.argmax(v)), 'fine': [share, pairs], 'collapse': list(fine_share(v, ap, lo=FINE[1], hi=1e9)),
            'inside_training': inside_training(v, ap, labels, runs)}


def read_class(c, cls, h_in, h_sh, g_in, g_sh, n, ap, ent, runs, labels, pair):
    """Everything of one class. h_in (cand, partners, bins, levels, S), h_sh (cand, partners, bins, levels, S, Y_e)."""
    bev, d3 = np.array([a[0] for a in ap]), np.array([a[1] for a in ap])
    free = h_sh.sum(-1)                                                  # over Y_e: the annotations are not used
    per_b = np.stack([V.statistic(free[:, q])[0] for q in range(free.shape[1])], 1)
    tau_b = np.stack([V.statistic(free[:, q])[1] for q in range(free.shape[1])], 1)
    per_a = np.stack([V.statistic(h_in[:, q])[0] for q in range(h_in.shape[1])], 1)
    crit = {}
    for g, q in pair['groups'].items():
        crit['B/' + g] = per_b[:, list(q)].mean(1)
        crit['A/' + g] = per_a[:, list(q)].mean(1)
    crit['C'] = V.same_task(g_in[0][c], g_in[1][c], n, runs)
    crit['C_e'] = V.same_task(g_sh[0][c], g_sh[1][c], n, runs)
    crit['E'] = -np.where(np.isnan(ent), np.inf, ent)
    crit['B_Y'] = V.statistic(h_sh[:, 0].sum(-2))[0]                     # D_e against Y_e: ANALYSIS
    out = {'eps': EPS[cls], 'ap_bev': bev.tolist(), 'ap_3d': d3.tolist(), 'criteria': {}, 'kappa_B': {},
           'threshold_B': {g: [[float(V.GRID[t]) for t in tau_b[i, list(q)]] for i in range(len(bev))]
                           for g, q in pair['groups'].items()}}
    for name, v in crit.items():
        out['criteria'][name] = criterion_summary(v, bev, d3, runs, labels)
    for g, qs in pair['groups'].items():
        k = np.array([[V.kappa(h_sh[i, q], tau_b[i, q]) for q in qs] for i in range(len(bev))]).mean(1)
        out['kappa_B'][g] = {w: k[:, j].tolist() for j, w in enumerate(('corr_DS', 'corr_DY', 'corr_SY', 'kappa'))}
    p = pair['primary']
    main = crit['B/' + p]
    others = {x: crit[x] for x in ('A/' + p, 'C', 'C_e', 'E')}
    diff = {x: share_difference(main, v, bev, runs) for x, v in others.items()}
    share, pairs = out['criteria']['B/' + p]['fine']
    nt = fine_trainings(bev, runs)
    out['against'] = diff
    sides = out['criteria']['B/' + p]['inside_training']
    out['reading'] = {
        'fine': fine_verdict(share, pairs, nt, {x: (out['criteria'][x]['fine'][0], diff[x][0]) for x in others})
        if cls in READ else 'not read',
        'fine_pairs': pairs, 'fine_trainings': nt,
        'selects': V.verdict(out['criteria']['B/' + p]['rho'], out['criteria']['B/' + p]['regret']) if cls in READ
        else 'not read',
        'inside_training': {side: (v if v[1] >= MIN_SIDE else [v[0], v[1], 'not read']) for side, v in sides.items()},
        'surface_reads_ap': out['criteria']['B_Y']['fine'][0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True, choices=sorted(PAIRS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max_frames', type=int, default=None)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    pair = PAIRS[a.pair]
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

    entries = [(label, run, V.resolve(p)) for label, run, p in pair['candidates']]
    labels, runs = [e[0] for e in entries], [e[1] for e in entries]
    if len(set(labels)) != len(entries) or len({e[2] for e in entries}) != len(entries):
        raise RuntimeError('an entry is listed twice')
    scfg = train_seg.load_cfg(pair['seg_cfg'])
    cmap = build_class_map(scfg.DATA.CLASS_MAP)
    G.update(P=P, root=scfg.DATA.ROOT, device=pair['device'], pred=pair['pred'], partners=pair['partners'],
             ids=[[cmap.names.index(x) for x in v] for v in CLASSES.values()])
    cfg = EasyDict()
    cfg_from_yaml_file(DET_CFG, cfg)
    cfg.DATA_CONFIG_TAR.LIDAR_DEVICE = pair['device']
    log = logging.getLogger('cross_task_shell')
    log.addHandler(logging.NullHandler())
    infos = PandasetDataset(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, training=False,
                            logger=log).pandaset_infos
    gts = pickle.load(open(GT % pair['device'], 'rb'))
    seq_of = [str(i['sequence']).zfill(3) for i in infos]
    if len(gts) != len(infos) or any(g['frame_idx'] != f['frame_idx'] for g, f in zip(gts, infos)):
        raise ValueError('GT cache and infos out of order')
    use, ap_use = frame_sets(seq_of, lambda s: has_semseg(G['root'], s), pair['ref_frames'], a.max_frames)
    G['frames'] = {}
    for pos, i in enumerate(use):
        G['frames'].setdefault(seq_of[i], []).append((pos, int(infos[i]['frame_idx'])))
    G['gts'], G['gts_ap'], G['official'], G['dets'], G['dets_ap'] = \
        [gts[i] for i in use], [gts[i] for i in ap_use], load_official_eval(), [], []
    for label, _, path in entries:
        d = pickle.load(open(path, 'rb'))
        if len(d) != len(gts) or any(d[i]['frame_id'] != gts[i]['frame_idx'] for i in range(len(gts))):
            raise ValueError('%s: the predictions are not the val frames in order' % label)
        f = [{q: np.asarray(d[i][q]) for q in ('boxes_lidar', 'name', 'score')} | {'frame_id': d[i]['frame_id']}
             for i in range(len(d))]
        G['dets'].append([f[i] for i in use])
        G['dets_ap'].append([f[i] for i in ap_use])
    names = {str(x) for d in G['dets'] + G['dets_ap'] for f in d for x in f['name']}
    if not names <= set(CLASSES):
        raise ValueError('class names %s' % names)
    print('%s: %d candidates of %d trainings, %d frames of %d sequences, AP on %d frames, e %s'
          % (a.pair, len(entries), len(set(runs)), len(use), len(G['frames']), len(ap_use),
             {c: round(e, 4) for c, e in EPS.items()}), flush=True)

    os.makedirs(a.out, exist_ok=True)
    if pair['reference'] == 'part B':
        ref = json.load(open(V.PART_B))['rows']
        want = {(k, c): ref[r][c]['ap'][0] for r, k in (('s666', 0), ('s667', 3)) for c in READ}
        name = {(k, c): '%s %s' % (r, c) for r, k in (('s666', 0), ('s667', 3)) for c in READ}
    else:
        want = {(labels.index(lab), c): v for (lab, c), v in pair['reference'].items()}
        name = {(labels.index(lab), c): '%s %s' % (lab, c) for (lab, c) in pair['reference']}
    with multiprocessing.get_context('fork').Pool(a.workers) as pool:
        aps = {(k, c): v for k, c, v in pool.imap_unordered(one_ap, sorted(want))}
        off = {name[j]: abs(aps[j][0] - v) for j, v in want.items()}      # checked before any statistic is counted
        print('procedure %s' % off, flush=True)
        if max(off.values()) > pair['tolerance']:
            raise RuntimeError('the AP does not reproduce the reference: %s' % off)
        parts = sorted(pool.imap_unordered(one_sequence, sorted(G['frames'])), key=lambda x: x[0])
        print('points counted', flush=True)
        if not a.max_frames:
            aps |= {(k, c): v for k, c, v in pool.imap_unordered(
                one_ap, [(k, c) for k in range(len(entries)) for c in CLASSES if (k, c) not in aps])}
    h_in, h_sh = sum(p[1] for p in parts), sum(p[2] for p in parts)
    g_in = [sum(p[3][j] for p in parts) for j in range(2)]
    g_sh = [sum(p[4][j] for p in parts) for j in range(2)]
    n, match = sum(p[5] for p in parts), sum(p[6] for p in parts)
    if not ((h_in.sum((3, 4, 5)) == n.sum()).all() and (h_sh.sum((3, 4, 5, 6)) == n.sum()).all()):
        raise RuntimeError('points lost in the histograms')
    if match[0] < MATCH * match[1]:
        raise RuntimeError('the read points repeat the box point counts of only %d of %d boxes' % tuple(match))
    out = {'pair': a.pair, 'frames': len(use), 'ap_frames': len(ap_use), 'procedure': off, 'sequences': [p[0] for p in parts], 'points_per_bin': n.tolist(),
           'box_point_check': match.tolist(), 'bins': V.BINS, 'grid': V.GRID.tolist(), 'eps': EPS,
           'partners': pair['partners'], 'primary': pair['primary'], 'target_trained': pair['target_trained'],
           'entries': [{'label': e[0], 'run': e[1], 'pkl': e[2]} for e in entries], 'classes': {}}
    np.savez_compressed(os.path.join(a.out, 'hist.npz'), h_in=h_in, h_sh=h_sh, gi0=g_in[0], gi1=g_in[1], gs0=g_sh[0],
                        gs1=g_sh[1], n=n)
    print('box point check %d / %d' % tuple(match), flush=True)
    if a.max_frames:
        print('quick check passed: no statistic is printed and nothing is read')
        return
    for c, cls in enumerate(CLASSES):
        ent = [V.one_entropy(d, cls) for d in G['dets']]
        out['classes'][cls] = read_class(c, cls, h_in[:, c], h_sh[:, c], g_in, g_sh, n,
                                         [aps[k, cls] for k in range(len(entries))], ent, runs, labels, pair)
    json.dump(out, open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    for cls, v in out['classes'].items():
        print('\n%s (e %.3f m)  %s' % (cls, v['eps'], json.dumps(v['reading'])))
        for name, x in v['criteria'].items():
            print('  %-8s rho %.3f (3D %.3f)  regret %5.2f  pick %-20s fine %.3f of %d  collapse %s  inside %s'
                  % (name, x['rho'], x['rho_3d'], x['regret'], labels[x['pick']], x['fine'][0], x['fine'][1],
                     x['collapse'], x['inside_training']))
        print('  fine share of B minus: %s' % {k: np.round(d, 3).tolist() for k, d in v['against'].items()})


if __name__ == '__main__':
    main()
