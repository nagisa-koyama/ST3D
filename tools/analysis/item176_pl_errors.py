"""Item 176 (experiments_md 20261003_05 §5 item 176, readings fixed there before any number): what does the pseudo-labeled student do
better than its teacher and than the control with the pseudo-label loss at zero? Six pairs, CenterPoint, Car. ANALYSIS: target val
labels (and target train labels in `labels`) are read to explain a result, nothing trains and nothing feeds a method.

    python3 analysis/item176_pl_errors.py gt     PAIR OUT               # ground truth in the evaluator's format, point counts
    python3 analysis/item176_pl_errors.py score  PAIR OUT [--workers N] # AP, corrected AP, AP by range and points, found and lost cars
    python3 analysis/item176_pl_errors.py labels PAIR OUT               # the pseudo-labels against the target's TRAIN labels
    python3 analysis/item176_pl_errors.py read   OUT                    # tables and the fixed readings

PAIR = N2K | N2W | L2N | P2N | W2L | W2N. Rows: S0 source-only, T teacher, E control, PL / PL2 students of seeds 666 / 667, O oracle, as
stored by the runs of the paper's main results table. AP: the official evaluator on CPU (item 175's functions), Car, moderate.
Corrections (part B; iou = BEV IoU of a detection with a labelled car, ignored cars included):
- box:    a detection takes size, centre and heading of the car it overlaps most, if iou >= 0.1. size / centre / yaw: that part alone.
- fp:     detections that overlap no car by 0.1 are removed.
- miss:   labelled cars that no detection overlaps by 0.1 are ignored.
Tests: tests/test_item176_pl_errors.py.
"""
import argparse
import copy
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
for _p in (TOOLS, TOOLS / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import item175_car_selection as m175  # noqa: E402

RUNS = '/home/koyama/data/wandb/run-%s/files/eval/eval_with_train/epoch_%d/val/result.pkl'
OUTD = str(TOOLS.parent / 'output') + '/'
AC = 'da-ieee-access/'
L40 = 'da-ieee-access-analysis/item146/centerpoint-item146-w-on-lyft40-ruleg/'
LINK = 0.1                          # a detection belongs to a car from this BEV IoU on (parts B and C)
NUS_O = (31818, RUNS % ('20261105_122438-ftp96tq4', 20), 44.9091, 26.3385)

# pair -> target, dataset config of the target block, {row: (job, result.pkl, logged Car BEV, logged Car 3D)}, run of the pseudo-labels
PAIRS = {
    'N2K': dict(target='kitti', cfg=None, labels='20261207_224727-lc2fy66o', rows={
        'S0': (25743, OUTD + AC + 'centerpoint-sourceonly-nuscenes2kitti/20261107_i33f/eval/epoch_20/val/i33f_kitti_s666/result.pkl', 41.5709, 22.5780),
        'T': (29354, OUTD + AC + 'centerpoint-accum-procdepth-nuscenes2kitti/20261207_item105/eval/epoch_20/val/item105_teacher_29354_ep20/result.pkl', 73.1383, 42.6475),
        'E': (38846, RUNS % ('20261209_065033-n2ppzcxj', 20), 74.5608, 50.1621),
        'PL': (38624, RUNS % ('20261207_224727-lc2fy66o', 20), 76.6468, 44.9455),
        'PL2': (38627, RUNS % ('20261207_233115-gljflfql', 20), 75.3008, 41.3318),
        'O': (40943, RUNS % ('20261218_172709-b6sji31y', 152), 84.3041, 74.3840)}),
    'N2W': dict(target='waymo', cfg=m175.WAYMO_CFG, labels='20261018_143343-emkcgj5y', rows={
        'S0': (25743, OUTD + AC + 'centerpoint-sourceonly-nuscenes2waymo/20261202_item84/eval/epoch_20/val/i84_n2w_none_25743/result.pkl', 2.2002, None),
        'T': (29354, OUTD + AC + 'centerpoint-accum-procdepth-nuscenes2waymo/20261017_a4_stage2/eval/epoch_20/val/a4_teacher_ruleG_m0044/result.pkl', 49.2636, 24.3701),
        'E': (38662, OUTD + AC + 'centerpoint-accum-procdepth-st3d-nuscenes2waymo/i104_En666_none/eval/epoch_20/i104_En666_none/result.pkl', 51.1759, 26.6504),
        'PL': (29511, RUNS % ('20261018_143343-emkcgj5y', 20), 53.8971, 28.6042),
        'PL2': (40089, OUTD + AC + 'centerpoint-accum-procdepth-st3d-nuscenes2waymo/20261214_item130_s667/eval/epoch_20/val/i130_s667_ep20/result.pkl', 53.8502, 28.7389),
        'O': (31624, RUNS % ('20261104_145730-026efrl5', 7), 65.6287, 50.9544)}),
    'L2N': dict(target='nuscenes', cfg='cfgs/da-ieee-access/centerpoint-ringpattern-v2-st3d-lyft2nuscenes.yaml', labels='20261223_003148-afai90ea', rows={
        'S0': (25835, RUNS % ('20260924_111041-ldb35c2o', 30), 23.1743, 10.1647),
        'T': (39988, RUNS % ('20261213_223427-itfkc9od', 30), 31.2876, 13.7874),
        'E': (42490, RUNS % ('20261224_105638-1ciekez9', 30), 32.4546, 14.9051),
        'PL': (41990, RUNS % ('20261223_003148-afai90ea', 30), 33.6717, 15.8230),
        'PL2': (41991, RUNS % ('20261223_004721-efv3zkhe', 30), 34.1092, 15.8643), 'O': NUS_O}),
    'P2N': dict(target='nuscenes', cfg='cfgs/da-ieee-access/centerpoint-ringpattern-st3d-pandaset2nuscenes.yaml', labels='20261023_125815-j2xg7mqu', rows={
        'S0': (26533, RUNS % ('20260929_043502-7jdabg72', 115), 27.3223, 13.0752),
        'T': (28034, RUNS % ('20261010_193142-lf9c36yn', 115), 33.9326, 15.4780),
        'E': (42488, RUNS % ('20261224_105634-v98d4k9e', 115), 34.5963, 16.2951),
        'PL': (30230, RUNS % ('20261023_125815-j2xg7mqu', 115), 35.2560, 15.6411),
        'PL2': (30300, RUNS % ('20261024_025023-mk80nb4z', 115), 35.5029, 16.1796), 'O': NUS_O}),
    'W2L': dict(target='lyft', cfg='cfgs/da-ieee-access/item162/centerpoint-ringpattern-st3d-waymo2lyft40.yaml', labels='20261226_124848-r6679g75', rows={
        'S0': (31624, OUTD + L40 + 'i146_w-on-lyft40-ruleg_none_s666_31624/eval/epoch_7/i146_w-on-lyft40-ruleg_none_s666_31624/result.pkl', 61.3300, 42.9964),
        'T': (41865, OUTD + L40 + 'i146p2_w2lyft40-lattice_none_s666_41865/eval/epoch_7/i146p2_w2lyft40-lattice_none_s666_41865/result.pkl', 65.2405, 46.5558),
        'E': (43686, RUNS % ('20261226_212039-si7tsqhq', 7), 65.8749, 47.4584),
        'PL': (43625, RUNS % ('20261226_124848-r6679g75', 7), 66.3093, 48.5845),
        'PL2': (43684, RUNS % ('20261226_165613-piogn3j1', 7), 66.3892, 48.6958),
        'O': (31978, RUNS % ('20261106_145000-1r0c9h3f', 30), 76.6002, 59.9424)}),
    'W2N': dict(target='nuscenes', cfg='cfgs/da-ieee-access/centerpoint-ringpattern-st3d-waymo2nuscenes.yaml', labels='20261017_212145-zy379iy1', rows={
        'S0': (31624, OUTD + AC + 'centerpoint-sourceonly-waymo/i146chk_W2N_none_s666_31624/eval/epoch_7/i146chk_W2N_none_s666_31624/result.pkl', 26.5782, 11.1373),
        'T': (27807, RUNS % ('20261008_212958-87h61vfd', 7), 36.1179, 16.7306),
        'E': (42486, RUNS % ('20261224_101549-x0znmaqk', 7), 36.4090, 16.3959),
        'PL': (29334, RUNS % ('20261017_212145-zy379iy1', 7), 36.6834, 16.3300),
        'PL2': (38592, RUNS % ('20261207_190605-hlpm1aef', 7), 36.7107, 16.7799), 'O': NUS_O}),
}
ROWS = ['S0', 'T', 'E', 'PL', 'PL2', 'O']
NAMES = dict(N2K='N->K', N2W='N->W', L2N='L->N', P2N='P_s->N', W2L='W->L_40', W2N='W->N')
READ = ['N2K', 'N2W', 'L2N']                      # student - teacher of 2 AP or more in Table main
GAIN_ORDER = ['N2W', 'N2K', 'L2N', 'P2N', 'W2L', 'W2N']   # by the two-seed student - teacher of Table main, largest first
FIXES = ['box', 'size', 'centre', 'yaw', 'fp', 'miss']
PARTS = dict(box=[0, 1, 2, 3, 4, 5, 6], size=[3, 4, 5], centre=[0, 1, 2], yaw=[6])
KEEP_KEYS = ('name', 'bbox', 'truncated', 'occluded', 'alpha', 'location', 'dimensions', 'rotation_y', 'score')
IOU_STATES = [(0.7, 2.0, '>= 0.7'), (0.5, 0.7, '0.5-0.7'), (LINK, 0.5, '0.1-0.5'), (-1.0, LINK, 'none')]


# ---------------------------------------------------------------- pure functions (tested)
def car_iou(iou, gt_names, det_names):
    """Detections x GT, zero unless a Car detection meets a Car or an ignored Van."""
    iou = np.array(iou, float)
    if iou.size == 0:
        return iou
    g = np.isin(np.asarray(gt_names)[:iou.shape[1]], ['Car', 'Van'])
    return iou * g[None, :] * (np.asarray(det_names) == 'Car')[:, None]


def corrected(d, db, gb, iou, how):
    """One frame's detections (KITTI format) after `box`, `size`, `centre` or `yaw` (module docstring)."""
    n = len(db)
    if n == 0 or iou.shape[1] == 0:
        return d
    j = iou.argmax(1)
    m = iou[np.arange(n), j] >= LINK
    new = db.copy()
    cols = PARTS[how]
    new[np.ix_(m, cols)] = gb[np.ix_(j[m], cols)]
    if 6 in cols:                                            # keep the detection's own direction along the axis
        new[np.cos(new[:, 6] - db[:, 6]) < 0, 6] += np.pi
    e = new - db
    d = dict(d)
    d['dimensions'] = np.asarray(d['dimensions'], float) + e[:, [3, 5, 4]]
    d['location'] = np.asarray(d['location'], float) + np.stack([-e[:, 1], -e[:, 2] + e[:, 5] / 2, e[:, 0]], 1)
    d['rotation_y'] = np.asarray(d['rotation_y'], float) - e[:, 6]
    return d


def fix(name, v):
    """(GT, detections) of one frame after correction `name`; `none` leaves both."""
    g, d, gb, db, gp, dp, iou = v
    if name == 'none':
        return g, d
    if name in PARTS:
        return g, corrected(d, db, gb, iou, name)
    best_d = iou.max(1) if iou.shape[1] else np.zeros(len(db))
    best_g = iou.max(0) if iou.shape[0] else np.zeros(len(gb))
    if name == 'fp':
        return m175.restrict(g, d, np.ones(len(gb), bool), best_d >= LINK)
    assert name == 'miss', name
    return m175.restrict(g, d, best_g >= LINK, np.ones(len(db), bool))


def greedy(iou, scores, gt_state, det_ignored, thr=0.7):
    """Greedy matching in descending score. gt_state: 0 counted, 1 ignored, -1 other. Each detection takes the free counted car of
    highest IoU >= thr, else an ignored one. Returns (score of the match per GT, -1 = none; tp and counted flag per detection)."""
    n, m = iou.shape
    got, tp, counted = np.full(m, -1.0), np.zeros(n, bool), np.zeros(n, bool)
    free = np.ones(m, bool)
    for i in np.argsort(-np.asarray(scores, float), kind='stable'):
        for state in (0, 1):
            c = np.flatnonzero(free & (gt_state == state) & (iou[i] >= thr))
            if len(c):
                j = c[iou[i, c].argmax()]
                free[j] = False
                if state == 0:
                    got[j], tp[i], counted[i] = scores[i], True, True
                break
        else:
            counted[i] = not det_ignored[i]
    return got, tp, counted


def iou_state(x):
    """Index into IOU_STATES of a best IoU."""
    return np.select([np.asarray(x) >= lo for lo, _, _ in IOU_STATES], range(len(IOU_STATES)))


def main_part(gain, gain_fixed):
    """Part x is a main part of the gain if correcting x takes away at least half of it at every seed (gains must be positive)."""
    return all(g > 0 and (g - f) >= 0.5 * g for g, f in zip(gain, gain_fixed))


def rank_corr(a, b):
    """Spearman's correlation, average ranks for ties."""
    def rk(x):
        x = np.asarray(x, float)
        return np.array([np.mean(np.flatnonzero(np.sort(x) == v)) for v in x])
    a, b = rk(a) - np.mean(rk(a)), rk(b) - np.mean(rk(b))
    return float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))


def label_counts(ps, gt, iou, thrs=(0.7, 0.5)):
    """One frame: positives (n, 9) by score against labelled cars. Counts, and the matched pairs at IoU 0.5."""
    from item131_pl_quality import match_one_to_one
    out = dict(pos=len(ps), gt=len(gt))
    for t in thrs:
        tp, used = match_one_to_one(iou, ps[:, 8] if len(ps) else np.zeros(0), t)
        out['tp%g' % t], out['rec%g' % t] = int(tp.sum()), int(used.sum())
    out['far'] = int(np.sum(iou.max(1) < LINK)) if len(ps) and len(gt) else len(ps)
    j = iou.argmax(1) if len(ps) and len(gt) else np.zeros(0, int)
    m = iou[np.arange(len(j)), j] >= 0.5
    out['ratio'] = ps[:len(j)][m, 3:6] / gt[j[m], 3:6] if len(j) else np.zeros((0, 3))
    return out


# ---------------------------------------------------------------- data (container)
def slim(annos):
    return [{k: a[k] for k in KEEP_KEYS if k in a} for a in annos]


def build_dataset(cfg_path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.utils import common_utils
    os.chdir(TOOLS)
    cfg = cfg_from_yaml_file(cfg_path, EasyDict())
    block = cfg.DATA_CONFIG_TAR
    ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=cfg.CLASS_NAMES, root_path=None, training=False, logger=common_utils.create_logger(),
                                 model_ontology=cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None))
    return ds, list(cfg.CLASS_NAMES)


def to_kitti(pair, ctx, dets):
    """(GT, detections) in the evaluator's format, exactly as the target's own evaluation path converts them."""
    t = PAIRS[pair]['target']
    if t == 'kitti':
        return ctx['annos'], dets
    if t == 'waymo':
        import item50_waymo_rings as m50
        d, g, _, _ = m50.kitti_view(dets, ctx['annos'])
        return g, d
    import item55_nusc_rings as m55
    import kitti_eval_cpu
    kitti_eval_cpu.load_official_eval()                        # the evaluator's module needs CUDA to be imported unless its kernel is replaced first
    if 'ds' not in ctx:
        ctx['ds'], ctx['classes'] = build_dataset(PAIRS[pair]['cfg'])
    return m55.capture(ctx['ds'], dets, ctx['classes'])


def load_ctx(pair, out):
    """Frame ids, LiDAR boxes and cloud keys of the target's val split."""
    p = PAIRS[pair]
    if p['target'] in ('kitti', 'waymo'):
        ids, annos, boxes, keys = m175.load_gt(p['target'], out)
        return dict(ids=ids, annos=annos, boxes=boxes, keys=keys)
    ds, classes = build_dataset(p['cfg'])
    ids = [Path(i['lidar_path']).stem for i in ds.infos]
    boxes = [np.asarray(i['gt_boxes'], float).reshape(-1, i['gt_boxes'].shape[-1])[:, :7] for i in ds.infos]
    return dict(ids=ids, annos=None, boxes=boxes, keys=[str(ds.root_path / i['lidar_path']) for i in ds.infos], ds=ds, classes=classes)


def load_xyz(target, key):
    if target in ('kitti', 'waymo'):
        return m175.load_xyz(target, key)
    p = np.fromfile(key, np.float32)
    return p[:len(p) // 5 * 5].reshape(-1, 5)[:, :3]


def load_dets(pair, row, ids):
    dets = pickle.load(open(PAIRS[pair]['rows'][row][1], 'rb'))
    if PAIRS[pair]['target'] == 'kitti':
        by = {d['frame_id']: d for d in dets}
        return [by[i] for i in ids]
    assert len(dets) == len(ids), (pair, row, len(dets), len(ids))
    assert all(str(d['frame_id']) == str(i) for d, i in zip(dets, ids) if 'frame_id' in d), '%s %s: frames do not align' % (pair, row)
    return dets


def _count_frame(task):
    target, key, gt, dets = task
    xyz = load_xyz(target, key)
    return m175.count_points(xyz, gt), [m175.count_points(xyz, b) for b in dets]


def cmd_gt(a):
    """KITTI-format annotations and boxes of every row, and the points in every GT and detected box, one file per row."""
    import multiprocessing as mp
    import _init_path  # noqa: F401
    ctx = load_ctx(a.pair, a.out)
    target = PAIRS[a.pair]['target']
    db_all = []
    for row in ROWS:
        dets = load_dets(a.pair, row, ctx['ids'])
        db = [np.asarray(d['boxes_lidar'], float).reshape(len(d['name']), -1)[:, :7] if len(d['name']) else np.zeros((0, 7)) for d in dets]
        g, d = to_kitti(a.pair, ctx, copy.deepcopy(dets))
        assert all(len(x['name']) == len(b) for x, b in zip(d, db))
        pickle.dump(dict(d=slim(d), db=db), open(Path(a.out) / ('%s_%s_dets.pkl' % (a.pair, row)), 'wb'))
        db_all.append(db)
        print(a.pair, row, 'frames', len(d), 'boxes', sum(map(len, db)), flush=True)
    assert all(len(x['name']) >= len(b) for x, b in zip(g, ctx['boxes']))
    tasks = [(target, ctx['keys'][i], ctx['boxes'][i], [db[i] for db in db_all]) for i in range(len(ctx['ids']))]
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = pool.map(_count_frame, tasks, chunksize=16)
    pickle.dump(dict(g=slim(g), gb=ctx['boxes'], ids=ctx['ids'], gp=[r[0] for r in res], dp={row: [r[1][k] for r in res] for k, row in enumerate(ROWS)}),
                open(Path(a.out) / ('%s_gt.pkl' % a.pair), 'wb'))
    cars = np.concatenate([r[0][np.asarray(x['name'])[:len(r[0])] == 'Car'] for r, x in zip(res, g)])
    print(a.pair, 'labelled cars', len(cars), 'without a point %.4f, median points %g' % (np.mean(cars == 0), np.median(cars)), flush=True)


_G = {}


def _init(pair, out):
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    import _init_path  # noqa: F401
    import kitti_eval_cpu
    m175._G['official'] = kitti_eval_cpu.load_official_eval()
    _G['gt'] = pickle.load(open(Path(out) / ('%s_gt.pkl' % pair), 'rb'))
    _G['out'] = out


def views(pair, row):
    G = _G['gt']
    D = pickle.load(open(Path(_G['out']) / ('%s_%s_dets.pkl' % (pair, row)), 'rb'))
    out = []
    for g, d, gb, db, gp, dp in zip(G['g'], D['d'], G['gb'], D['db'], G['gp'], G['dp'][row]):
        out.append((g, d, gb, db, gp, dp, car_iou(m175.bev_iou(db, gb), g['name'], d['name'])))
    return out


def bins(v, kind, k):
    """Item 175's bins, with the detections' link to `Car` rows only."""
    g, d, gb, db, gp, dp, iou = v
    car = iou * (np.asarray(g['name'])[:iou.shape[1]] == 'Car')[None, :] if iou.size else iou
    return m175.selection(None, '%s%d' % (kind, k), (g, d, gb, db, gp, dp, car))


def matches(vs):
    """Greedy matches at BEV IoU 0.7 on the metric's counted cars, per frame, and the best IoU of any detection with each car."""
    off, got, best, sc, tp = m175._G['official'], [], [], [], []
    for g, d, gb, db, gp, dp, iou in vs:
        _, ig, idt, _ = off.clean_data(g, d, 0, 1)
        ig, idt = np.asarray(ig)[:len(gb)], np.asarray(idt)
        car = np.flatnonzero(np.asarray(d['name']) == 'Car')
        s = np.asarray(d['score'], float)[car]
        a, t, c = greedy(iou[car], s, ig, idt[car] == 1)
        got.append(a[ig == 0]); best.append((iou[car].max(0) if len(car) else np.zeros(len(gb)))[ig == 0])
        sc.append(s[c]); tp.append(t[c])
    return dict(got=np.concatenate(got), best=np.concatenate(best), score=np.concatenate(sc), tp=np.concatenate(tp))


def _score_row(task):
    pair, row = task
    vs = views(pair, row)
    res = {}
    for name in ['none'] + FIXES:
        gts, dts = zip(*[fix(name, v) for v in vs])
        res[name] = m175.ap_of(gts, dts)
        print(pair, row, name, res[name], flush=True)
    for kind, n in (('r', len(m175.R_EDGES) - 1), ('p', len(m175.P_EDGES) - 1)):
        for k in range(n):
            gts, dts = zip(*[bins(v, kind, k) for v in vs])
            res['%s%d' % (kind, k)] = m175.ap_of(gts, dts)
    pickle.dump(matches(vs), open(Path(_G['out']) / ('%s_%s_match.pkl' % (pair, row)), 'wb'))
    shares = [0, 0, 0]
    for g, d, gb, db, gp, dp, iou in vs:
        c = np.asarray(d['name']) == 'Car'
        b = iou.max(1)[c] if iou.shape[1] else np.zeros(c.sum())
        shares[0] += int(c.sum()); shares[1] += int((b < LINK).sum()); shares[2] += int((b >= 0.7).sum())
    print(pair, row, 'done', flush=True)
    return dict(row=row, job=PAIRS[pair]['rows'][row][0], logged=PAIRS[pair]['rows'][row][2:], ap=res, residuals=m175.residuals(vs),
                boxes=dict(all=shares[0], away=shares[1], fit=shares[2]))


def cmd_score(a):
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(a.pair, a.out)) as pool:
        out = pool.map(_score_row, [(a.pair, r) for r in ROWS], chunksize=1)
    json.dump(out, open(Path(a.out) / ('%s_scores.json' % a.pair), 'w'), indent=1)
    print('scored', a.pair, flush=True)


# ---------------------------------------------------------------- part D
def train_labels(pair, frames, stride):
    """{frame id: (labelled cars with a LiDAR point (n, 7), mask function for the pseudo-labels or None)}."""
    t = PAIRS[pair]['target']
    out = {}
    if t == 'kitti':
        from item131_pl_quality import KITTI_INFOS, in_fov
        for i in pickle.load(open(KITTI_INFOS, 'rb')):
            a, fid = i['annos'], i['point_cloud']['lidar_idx']
            b = np.asarray(a['gt_boxes_lidar'], float).reshape(-1, 7)
            m = (np.asarray(a['name'])[:len(b)] == 'Car') & (np.asarray(a['num_points_in_gt'])[:len(b)] > 0)
            m &= in_fov(b[:, :3], i['calib'], i['image']['image_shape'])
            shift = 1.7                                       # DATA_CONFIG_TAR.SHIFT_COOR z of the student
            out[fid] = (b[m], lambda p, c=i['calib'], s=i['image']['image_shape'], z=shift: in_fov(p[:, :3] - [0, 0, z], c, s))
    elif t == 'waymo':
        L = pickle.load(open('/home/koyama/data/item106/plgt_a4_waymo_train_si10_shiftz-0.044.pkl', 'rb'))['labels']
        for fid in sorted(L)[::stride]:
            b = np.asarray(L[fid]['gt_boxes'], float).reshape(-1, 9)
            out[fid] = (b[b[:, 7] == 1, :7], None)
    else:
        f = dict(nuscenes='/home/koyama/data/nuscenes_full_v_1_0/v1.0-trainval/nuscenes_infos_10sweeps_train.pkl',
                 lyft=str(TOOLS.parent / 'data/lyft/trainval/lyft_infos_train.pkl'))[t]
        infos = [i for i in pickle.load(open(f, 'rb')) if Path(i['lidar_path']).stem in frames]
        for i in infos[::stride]:
            b = np.asarray(i['gt_boxes'], float)[:, :7]
            m = np.asarray(i['gt_names']) == 'car'
            n = np.asarray(i['num_lidar_pts']) if 'num_lidar_pts' in i else m175.count_points(load_xyz(t, str(Path(f).parent / i['lidar_path'])), b)
            out[Path(i['lidar_path']).stem] = (b[m & (n > 0)], None)
    return out


def cmd_labels(a):
    import _init_path  # noqa: F401
    ps_all = pickle.load(open('/home/koyama/data/wandb/run-%s/files/ps_label/ps_label_e0.pkl' % PAIRS[a.pair]['labels'], 'rb'))
    gt = train_labels(a.pair, set(ps_all), 1 if PAIRS[a.pair]['target'] == 'kitti' else 5)
    edges = m175.R_EDGES
    tot, ratio, score = {}, [], []
    for fid, (gb, keep) in gt.items():
        p = np.asarray(ps_all[fid]['gt_boxes'], float).reshape(-1, 9)
        p = p[p[:, 7] == 1]
        if keep is not None and len(p):
            p = p[keep(p)]
        iou = m175.bev_iou(p[:, :7], gb)
        c = label_counts(p, gb, iou)
        ratio.append(c.pop('ratio'))
        score.append(p[:, 8])
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
        pr, gr = np.hypot(p[:, 0], p[:, 1]), np.hypot(gb[:, 0], gb[:, 1])
        pr = m175.inherit(pr, gr, iou)
        for k in range(len(edges) - 1):
            x, y = (pr >= edges[k]) & (pr < edges[k + 1]), (gr >= edges[k]) & (gr < edges[k + 1])
            c = label_counts(p[x], gb[y], iou[np.ix_(x, y)])
            for q in ('pos', 'gt', 'tp0.7', 'rec0.7'):
                tot['%s_r%d' % (q, k)] = tot.get('%s_r%d' % (q, k), 0) + c[q]
    r = np.concatenate(ratio)
    out = dict(pair=a.pair, frames=len(gt), counts=tot, ratio=[float(x) for x in np.median(r, 0)], score_median=float(np.median(np.concatenate(score))))
    json.dump(out, open(Path(a.out) / ('%s_labels.json' % a.pair), 'w'), indent=1)
    print(json.dumps(out), flush=True)


# ---------------------------------------------------------------- reading
def found_lost(A, B, p=0.7):
    """Cars found by B and not by A, and the reverse, each at its own score of pooled precision p; what A had on B's cars."""
    from pl_student_new_detections_source import tau_at_precision
    ta, tb = (tau_at_precision(m['score'], m['tp'], p)[0] for m in (A, B))
    fa, fb = (np.zeros(len(m['got']), bool) if np.isnan(t) else m['got'] >= t for m, t in ((A, ta), (B, tb)))
    new, lost = fb & ~fa, fa & ~fb
    n = np.bincount(iou_state(A['best'][new]), minlength=4) / max(new.sum(), 1)
    return dict(tau=(ta, tb), recall=(fa.mean(), fb.mean()), new=int(new.sum()), lost=int(lost.sum()), n=len(fa), state=[float(x) for x in n],
                lost_state=[float(x) for x in np.bincount(iou_state(B['best'][lost]), minlength=4) / max(lost.sum(), 1)])


def cmd_read(a):
    out, L = Path(a.out), {}
    S = {}
    for pair in GAIN_ORDER:
        f = out / ('%s_scores.json' % pair)
        if f.exists():
            S[pair] = {r['row']: r for r in json.load(open(f))}
        f = out / ('%s_labels.json' % pair)
        if f.exists():
            L[pair] = json.load(open(f))
    ap = lambda pair, row, name='none', m='bev07': S[pair][row]['ap'][name][m]  # noqa: E731
    print('CHECK recomputed - logged, Car BEV / 3D (not read above 0.1)')
    for pair in S:
        c = {r: (ap(pair, r) - S[pair][r]['logged'][0], None if S[pair][r]['logged'][1] is None else ap(pair, r, m='3d07') - S[pair][r]['logged'][1]) for r in ROWS}
        print('  %-8s %s%s' % (NAMES[pair], '  '.join('%s %+.3f/%s' % (r, x[0], '-' if x[1] is None else '%+.3f' % x[1]) for r, x in c.items()),
                               '' if all(abs(y) <= 0.1 for x in c.values() for y in x if y is not None) else '   FAILS'))
    for m, title in (('bev07', 'BEV 0.7'), ('3d07', '3D 0.7'), ('bev05', 'BEV 0.5'), ('3d05', '3D 0.5')):
        print('\nAP %s: S0 T E PL PL2 O | PL - T (666 / 667) | E - T | PL - E' % title)
        for pair in S:
            v = {r: ap(pair, r, m=m) for r in ROWS}
            print('  %-8s %s | %+6.2f / %+6.2f | %+6.2f | %+6.2f' % (NAMES[pair], ' '.join('%6.2f' % v[r] for r in ROWS), v['PL'] - v['T'], v['PL2'] - v['T'],
                                                                     v['E'] - v['T'], v['PL'] - v['E']))
    print('\nB. AP gained by one correction (BEV 0.7), per detector')
    for pair in S:
        for r in ROWS:
            print('  %-8s %-3s AP %6.2f | %s' % (NAMES[pair], r, ap(pair, r), '  '.join('%s %+6.2f' % (x, ap(pair, r, x) - ap(pair, r)) for x in FIXES)))
    for ref, stu in (('T', ('PL', 'PL2')), ('E', ('PL',)), ('S0', ('T',)), ('T', ('O',))):
        print('\nB. %s - %s: gain, then the part of it that goes away under each correction (BEV 0.7)' % (' / '.join(stu), ref))
        for pair in S:
            if (pair, ref) == ('N2W', 'S0'):
                continue
            g = [ap(pair, s) - ap(pair, ref) for s in stu]
            cells, mains = [], []
            for x in FIXES:
                gx = [ap(pair, s, x) - ap(pair, ref, x) for s in stu]
                cells.append('%s %s' % (x, '/'.join('%+6.2f' % (u - w) for u, w in zip(g, gx))))
                if main_part(g, gx):
                    mains.append(x)
            print('  %-8s %s | %s | main parts%s: %s' % (NAMES[pair], '/'.join('%+6.2f' % x for x in g), '  '.join(cells),
                                                         '' if pair in READ and ref == 'T' and stu[0] == 'PL' else ' (not a reading)', ', '.join(mains) or 'none'))
    print('\nC. Found at precision 0.7: recall of both | cars only the second finds | best IoU of the first\'s boxes on them (%s) | cars only the first finds' %
          ', '.join(x[2] for x in IOU_STATES))
    for ref, stu in (('T', 'PL'), ('T', 'PL2'), ('E', 'PL'), ('S0', 'T')):
        for pair in S:
            A, B = (pickle.load(open(out / ('%s_%s_match.pkl' % (pair, r)), 'rb')) for r in (ref, stu))
            x = found_lost(A, B)
            near = x['state'][0] + x['state'][1]
            print('  %-8s %-2s -> %-3s %.3f -> %.3f | %6d (%4.1f%%) | %s | near %.3f%s | %6d | %s' % (
                NAMES[pair], ref, stu, *x['recall'], x['new'], 100 * x['new'] / x['n'], ' '.join('%.3f' % s for s in x['state']), near,
                ' near misses' if near >= 2 / 3 else '', x['lost'], ' '.join('%.3f' % s for s in x['lost_state'])))
    print('\nD. Pseudo-labels on the target TRAIN split: frames, positives and cars per frame, precision 0.7 / 0.5, recall 0.7 / 0.5, share away from every car, size ratio l w h')
    ms = {}
    for pair in L:
        c, n = L[pair]['counts'], L[pair]['frames']
        ms[pair] = [c['tp0.7'] / c['pos'], c['rec0.7'] / c['gt'], c['rec0.5'] / c['gt']]
        print('  %-8s %5d | %5.1f %5.1f | %.3f / %.3f | %.3f / %.3f | %.3f | %s | score %.2f' % (
            NAMES[pair], n, c['pos'] / n, c['gt'] / n, c['tp0.7'] / c['pos'], c['tp0.5'] / c['pos'], c['rec0.7'] / c['gt'], c['rec0.5'] / c['gt'],
            c['far'] / c['pos'], ' '.join('%.3f' % x for x in L[pair]['ratio']), L[pair]['score_median']))
        print('           by range, precision 0.7 / recall 0.7: %s' % '  '.join('%.3f/%.3f' % (
            c['tp0.7_r%d' % k] / max(c['pos_r%d' % k], 1), c['rec0.7_r%d' % k] / max(c['gt_r%d' % k], 1)) for k in range(5)))
    if len(L) == 6 and len(S) == 6:
        gain = [np.mean([ap(p, s) - ap(p, 'T') for s in ('PL', 'PL2')]) for p in GAIN_ORDER]
        lab = [ap(p, 'PL') - ap(p, 'E') for p in GAIN_ORDER]
        meas = dict(precision07=[ms[p][0] for p in GAIN_ORDER], recall07=[ms[p][1] for p in GAIN_ORDER], recall05=[ms[p][2] for p in GAIN_ORDER],
                    teacher=[ap(p, 'T') for p in GAIN_ORDER], gap=[ap(p, 'O') - ap(p, 'T') for p in GAIN_ORDER])
        print('  gains PL - T  %s\n  gains PL - E  %s' % (' '.join('%+6.2f' % x for x in gain), ' '.join('%+6.2f' % x for x in lab)))
        for k, v in meas.items():
            rho = rank_corr(gain, v)
            print('  %-12s %s | rank correlation with PL - T %+.3f, with PL - E %+.3f -> %s' % (
                k, ' '.join('%7.3f' % x for x in v), rho, rank_corr(lab, v), 'orders the pairs as the gain does' if abs(rho) > 0.999 else 'does not order them'))
    print('\nE. Gain by range (0-10, 10-20, 20-30, 30-40, 40+ m) and by points (0, 1-9, 10-49, 50-199, 200-999, 1000+), BEV 0.7')
    for ref, stus in (('T', ('PL', 'PL2')), ('E', ('PL',))):
        for pair in S:
            far, few = [], []
            for s in stus:
                r = [ap(pair, s, 'r%d' % k) - ap(pair, ref, 'r%d' % k) for k in range(5)]
                q = [S[pair][s]['ap']['p%d' % k].get('bev07', np.nan) - S[pair][ref]['ap']['p%d' % k].get('bev07', np.nan) for k in range(6)]
                far.append(np.mean(r[3:]) >= 2 and np.mean(r[3:]) - np.mean(r[:2]) >= 2)
                few.append(np.mean(q[1:3]) >= 2 and np.mean(q[1:3]) - np.mean(q[4:]) >= 2)
                print('  %-8s %-3s - %s | %s | %s' % (NAMES[pair], s, ref, ' '.join('%+6.2f' % x for x in r), ' '.join('%+6.2f' % x for x in q)))
            if ref == 'T' and pair in READ:
                print('           -> %s, %s' % ('far' if all(far) else 'not far', 'few points' if all(few) else 'not few points'))
    print('\nBest detection per counted car: recall at BEV IoU 0.5 / 0.7, median size ratio l w h, |lon| |lat| |z| m; boxes away from every car')
    for pair in S:
        for r in ROWS:
            x = S[pair][r]['residuals'].get('metric')
            if x is None:
                continue
            b = S[pair][r]['boxes']
            print('  %-8s %-3s %.3f %.3f | %s | %s | %.3f of %d' % (NAMES[pair], r, x['recall05'], x['recall07'], ' '.join('%.3f' % y for y in x['size_ratio']),
                                                                    ' '.join('%.3f' % y for y in x['abs_lon_lat_z']), b['away'] / max(b['all'], 1), b['all']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    for c in ('gt', 'score', 'labels'):
        q = s.add_parser(c); q.add_argument('pair', choices=list(PAIRS)); q.add_argument('out'); q.add_argument('--workers', type=int, default=6)
    s.add_parser('read').add_argument('out')
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dict(gt=cmd_gt, score=cmd_score, labels=cmd_labels, read=cmd_read)[a.cmd](a)


if __name__ == '__main__':
    main()
