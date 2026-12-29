"""Item 175 (experiments_md 20261003_05 §5 item 175, readings fixed there before any number): does the metric's choice of cars
explain why, on IA-SSD, training on the accumulated clouds at a single frame's density (EQ) scores 6.5 AP below the single frame
(A1) on KITTI and 17.0 AP above it on Waymo? The same detectors give both. ANALYSIS: target val labels score, nothing trains and
nothing feeds a method.

    python3 analysis/item175_car_selection.py count  T OUT_DIR [--workers N]   # points in every GT and detected Car box
    python3 analysis/item175_car_selection.py score  T OUT_DIR [--workers N]   # Car AP per selection
    python3 analysis/item175_car_selection.py read   OUT_DIR                   # terms EQ - A1 and R - EQ per selection

T = kitti | waymo. Predictions: items 165 / 167's fixed-draw scorings as trained (`none`) of A1, EQ and R at seeds 666 / 667.
AP: the official evaluator on CPU (kitti_eval_cpu), Car, moderate, BEV and 3D, IoU 0.7 and 0.5. Selections of cars:
- metric:  what the reported number counts. KITTI moderate = image height > 25 px, occlusion <= 1, truncation <= 0.3. Waymo's
           path fabricates the 2D boxes, so every labelled vehicle counts. No metric here reads the number of points.
- all:     KITTI only, every labelled Car whatever its height, occlusion and truncation (as on Waymo).
- view25:  Waymo only, KITTI's image rule: inside +-40.6 deg of the driving direction, and f * dz / range > 25 px with KITTI's
           f = 721.5377, for GT (ignored otherwise) and detections (ignored otherwise, as the evaluator does). Occlusion is not
           labelled on Waymo.
- p<k>:    cars by LiDAR points in the GT box, range: by the x-y range of the box centre, on `metric`'s cars.
A GT Car outside a bin becomes Van (the evaluator's ignore path). A detection belongs to the bin of the GT Car it overlaps most
if that BEV IoU is at least 0.5, else to the bin of its own box; outside the bin it is dropped.
Beside: for `metric`'s cars, the best detection with BEV IoU >= 0.3: median size ratios, centre offsets, recall.
    python3 analysis/item175_car_selection.py boxes  T OUT_DIR [--workers N]   # item 175b: `metric` with corrected boxes
`boxes` (added after KITTI's values of `score` were read): the same AP after one part of the detected boxes is corrected.
scaled: every box's l, w, h divided by the detector's own median ratio to the counted cars (three numbers per detector).
gtsize / gtcentre / gtyaw: a detection takes the size / centre / heading of the GT Car it overlaps most, if that BEV IoU is >= 0.3.
Tests: tests/test_item175_car_selection.py.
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
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
OUT = TOOLS.parent / 'output'
INF = float('inf')
P_EDGES = [0, 1, 10, 50, 200, 1000, INF]
R_EDGES = [0.0, 10.0, 20.0, 30.0, 40.0, INF]
F_KITTI, HALF_VIEW = 721.5377, np.deg2rad(40.6)
K = 'da-ieee-access-pointrcnn/iassd-sourceonly-recount-pb-nuscenes2kitti-fovtar'
W = 'da-ieee-access-analysis/item167/iassd-pb-evalonly-n2w'
WAYMO_CFG = 'cfgs/da-ieee-access-analysis/item167/iassd-pb-evalonly-n2w.yaml'
JOBS = {('A1', 666): ('A1R', 30422), ('A1', 667): ('A1R', 30491), ('EQ', 666): ('EQ', 44513), ('EQ', 667): ('EQ', 44514),
        ('R', 666): ('A1R', 40374), ('R', 667): ('A1R', 40375)}
# T05 items 165 / 167, the same scorings, Car BEV / 3D as logged
LOGGED = {('kitti', 'A1', 666): (77.7058, 64.8801), ('kitti', 'A1', 667): (79.2030, 62.0261),
          ('kitti', 'EQ', 666): (71.4387, 50.8370), ('kitti', 'EQ', 667): (72.6984, 52.5356),
          ('kitti', 'R', 666): (77.6272, 58.6303), ('kitti', 'R', 667): (74.6682, 54.9255),
          ('waymo', 'A1', 666): (20.7346, 8.6754), ('waymo', 'A1', 667): (21.7641, 9.0280),
          ('waymo', 'EQ', 666): (37.7954, 20.3463), ('waymo', 'EQ', 667): (38.6215, 21.3262),
          ('waymo', 'R', 666): (43.8527, 21.7605), ('waymo', 'R', 667): (43.1806, 20.9350)}


def result_path(target, row, seed):
    fam, job = JOBS[(row, seed)]
    tag = 'i166_%s_%s_%s_none_%d_s%d' % (fam, 'K' if target == 'kitti' else 'W', row, job, seed)
    return OUT / (K if target == 'kitti' else W) / tag / 'eval' / 'epoch_20' / tag / 'result.pkl'


# ---------------------------------------------------------------- pure functions (tested)
def count_points(xyz, boxes):
    """Points inside each (x, y, z centre, dx, dy, dz, heading) box, faces included."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(boxes), int)
    if len(boxes) == 0 or len(xyz) == 0:
        return out
    tree = cKDTree(xyz[:, :2])
    hits = tree.query_ball_point(boxes[:, :2], np.hypot(boxes[:, 3], boxes[:, 4]) / 2 + 1e-3)
    for i, (idx, b) in enumerate(zip(hits, boxes)):
        if not idx:
            continue
        d = xyz[idx, :3] - b[:3]
        c, s = np.cos(b[6]), np.sin(b[6])
        lon, lat = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
        out[i] = np.sum((np.abs(lon) <= b[3] / 2) & (np.abs(lat) <= b[4] / 2) & (np.abs(d[:, 2]) <= b[5] / 2))
    return out


def inherit(det_value, gt_value, iou, min_iou=0.5):
    """A detection takes the value of the GT it overlaps most if that IoU is at least min_iou, else keeps its own."""
    out = np.array(det_value, dtype=float)
    if iou.shape[0] and iou.shape[1]:
        j = iou.argmax(1)
        best = iou[np.arange(len(j)), j]
        out[best >= min_iou] = np.asarray(gt_value, float)[j[best >= min_iou]]
    return out


def restrict(gt, dt, gt_in, dt_in):
    """Copies of one frame's annotations: GT Cars outside become Van (ignored), detections outside are dropped.

    gt_in covers the first len(gt_in) rows (KITTI stores DontCare rows after them, without a LiDAR box)."""
    gt, dt = dict(gt), dict(dt)
    names = np.array(gt['name'], dtype=object)
    head = names[:len(gt_in)]
    head[(head == 'Car') & ~np.asarray(gt_in, bool)] = 'Van'
    gt['name'] = names.astype(str)
    n = len(dt['name'])
    for k, v in dt.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            dt[k] = v[np.asarray(dt_in, bool)]
    return gt, dt


def with_heights(anno, heights, n_rows=None):
    """A copy whose first rows get 2D boxes of the given heights and no occlusion or truncation (the evaluator's rule then
    reads the height alone)."""
    anno = dict(anno)
    n = len(heights)
    box = np.array(anno['bbox'], dtype=np.float64).reshape(-1, 4).copy()
    box[:n] = np.stack([np.zeros(n), np.zeros(n), np.full(n, 50.0), heights], 1) if n else box[:0]
    anno['bbox'] = box
    for k in ('occluded', 'truncated'):
        if k in anno:
            v = np.array(anno[k], dtype=np.float64).copy()
            v[:n] = 0
            anno[k] = v
    return anno


def image_height(boxes):
    """KITTI-camera height in pixels of a LiDAR box, by the x-y range of its centre."""
    return F_KITTI * boxes[:, 5] / np.maximum(np.hypot(boxes[:, 0], boxes[:, 1]), 0.1)


def in_view(boxes):
    return np.abs(np.arctan2(boxes[:, 1], boxes[:, 0])) <= HALF_VIEW


def parse(text):
    """{'bev07', '3d07', 'bev05', '3d05'}: moderate Car AP_R40 from the evaluator's printed result."""
    lines = text.splitlines()
    out = {}
    for iou, head in (('07', 'Car AP_R40@0.70, 0.70, 0.70:'), ('05', 'Car AP_R40@0.70, 0.50, 0.50:')):
        block = lines[lines.index(head) + 1:lines.index(head) + 4]
        for name in ('bev', '3d'):
            out[name + iou] = float([ln for ln in block if ln.startswith(name)][0].split(':')[1].split(',')[1])
    return out


# ---------------------------------------------------------------- data (container)
def load_gt(target, out_dir):
    """(frame ids, KITTI-format GT annos, their LiDAR boxes, a point loader key per frame)."""
    import _init_path  # noqa: F401
    cache = Path(out_dir) / ('%s_gt.pkl' % target)
    if cache.exists():
        return pickle.load(open(cache, 'rb'))
    if target == 'kitti':
        infos = pickle.load(open(TOOLS.parent / 'data/kitti/kitti_infos_val.pkl', 'rb'))
        ids = [i['point_cloud']['lidar_idx'] for i in infos]
        d = (ids, [i['annos'] for i in infos], [np.asarray(i['annos']['gt_boxes_lidar'], float).reshape(-1, 7) for i in infos], ids)
    else:
        from easydict import EasyDict
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets import __all__ as DATASETS
        from pcdet.utils import common_utils
        os.chdir(TOOLS)
        cfg = cfg_from_yaml_file(WAYMO_CFG, EasyDict())
        block = cfg.DATA_CONFIG_TAR
        ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=cfg.CLASS_NAMES, root_path=None, training=False,
                                     logger=common_utils.create_logger(),
                                     model_ontology=cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None))
        d = ([i['frame_id'] for i in ds.infos], [i['annos'] for i in ds.infos],
             [np.asarray(i['annos']['gt_boxes_lidar'], float).reshape(-1, i['annos']['gt_boxes_lidar'].shape[-1])[:, :7]
              for i in ds.infos],
             [str(ds.data_path / i['point_cloud']['lidar_sequence'] / ('%04d.npy' % i['point_cloud']['sample_idx']))
              for i in ds.infos])
    pickle.dump(d, open(cache, 'wb'))
    print('%s frames %d' % (target, len(d[0])), flush=True)
    return d


def load_dets(target, row, seed, ids):
    dets = pickle.load(open(result_path(target, row, seed), 'rb'))
    if target == 'kitti':
        by = {d['frame_id']: d for d in dets}
        return [by[i] for i in ids]
    assert [d['frame_id'] for d in dets] == list(ids), 'frames do not align with the infos'
    return dets


def det_boxes(d):
    return np.asarray(d['boxes_lidar'], float).reshape(-1, 7) if len(d['name']) else np.zeros((0, 7))


def load_xyz(target, key):
    if target == 'kitti':
        return np.fromfile(TOOLS.parent / 'data/kitti/training/velodyne' / ('%s.bin' % key), np.float32).reshape(-1, 4)[:, :3]
    p = np.load(key)
    return p[p[:, 5] == -1][:, :3]                 # WaymoDataset.get_lidar: no-label-zone returns out


def _count_frame(task):
    target, key, gt, dets = task
    xyz = load_xyz(target, key)
    return count_points(xyz, gt), [count_points(xyz, b) for b in dets]


def cmd_count(a):
    import multiprocessing as mp
    ids, annos, boxes, keys = load_gt(a.target, a.out)
    rows = sorted(JOBS)
    dets = [load_dets(a.target, r, s, ids) for r, s in rows]
    tasks = [(a.target, keys[i], boxes[i], [det_boxes(d[i]) for d in dets]) for i in range(len(ids))]
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = pool.map(_count_frame, tasks, chunksize=16)
    pickle.dump(dict(gt=[r[0] for r in res], det={'%s_%d' % k: [r[1][j] for r in res] for j, k in enumerate(rows)}),
                open(Path(a.out) / ('%s_counts.pkl' % a.target), 'wb'))
    if a.target == 'kitti':
        own = np.concatenate([np.asarray(an['num_points_in_gt'])[:len(b)] for an, b in zip(annos, boxes)])
        mine = np.concatenate([r[0] for r in res])
        print('KITTI GT boxes %d, equal to the infos counts %.4f, median abs difference %.1f'
              % (len(mine), np.mean(own == mine), np.median(np.abs(own - mine))), flush=True)
    print('counted', a.target, flush=True)


# ---------------------------------------------------------------- scoring
_G = {}


def _init(target, out_dir):
    import _init_path  # noqa: F401
    import kitti_eval_cpu
    _G['official'] = kitti_eval_cpu.load_official_eval()
    _G['gt'] = load_gt(target, out_dir)
    _G['counts'] = pickle.load(open(Path(out_dir) / ('%s_counts.pkl' % target), 'rb'))


def bev_iou(a, b):
    import torch
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    r = boxes_bev_iou_cpu(torch.from_numpy(a.astype(np.float32)), torch.from_numpy(b.astype(np.float32)))
    return r.numpy() if hasattr(r, 'numpy') else np.asarray(r)


def views(target, row, seed):
    """Per frame: GT anno, detection anno (KITTI format), LiDAR boxes of both, points in both, BEV IoU of detections x GT Cars."""
    ids, annos, gboxes, _ = _G['gt']
    dets = load_dets(target, row, seed, ids)
    if target == 'waymo':
        import item50_waymo_rings as m50
        dts, gts, _, _ = m50.kitti_view(dets, annos)
    else:
        dts, gts = copy.deepcopy(dets), copy.deepcopy(annos)
    out = []
    for i in range(len(ids)):
        g, d, gb, db = gts[i], dts[i], gboxes[i], det_boxes(dets[i])
        car = np.array(g['name'])[:len(gb)] == 'Car'
        iou = bev_iou(db, gb) * car[None, :] if len(db) and len(gb) else np.zeros((len(db), len(gb)))
        out.append((g, d, gb, db, _G['counts']['gt'][i], _G['counts']['det']['%s_%d' % (row, seed)][i], iou))
    return out


def fine_parts(off, n_frames, frames_per_part=2):
    """Make the official code compare boxes in parts of `frames_per_part` frames. It compares every pair inside a part, 100 parts by
    default: 80 frames of Waymo a part, 40 times the pairs needed. The parts are summed, so AP does not depend on them. num_parts must
    leave a small remainder, since get_split_parts puts the whole remainder into one last part."""
    f = off.eval_class
    names = f.__code__.co_varnames[:f.__code__.co_argcount][-len(f.__defaults__):]
    assert names[-1] == 'num_parts', names
    f.__defaults__ = f.__defaults__[:-1] + (max(1, n_frames // frames_per_part),)


def ap_of(gts, dts):
    off = _G['official']
    fine_parts(off, len(gts))
    n = int(sum(off.clean_data(g, d, 0, 1)[0] for g, d in zip(gts, dts)))
    if n == 0:
        return dict(n_gt=0)
    text, _ = off.get_official_eval_result(list(gts), list(dts), ['Car'])
    return dict(n_gt=n, **parse(text))


def selection(target, name, v):
    g, d, gb, db, gp, dp, iou = v
    if name == 'metric':
        return g, d
    if name == 'all':
        return with_heights(g, np.full(len(gb), 50.0)), with_heights(d, np.full(len(db), 50.0))
    if name == 'view25':
        g2, d2 = with_heights(g, image_height(gb)), with_heights(d, image_height(db))
        return restrict(g2, d2, in_view(gb), in_view(db))
    kind, k = name[0], int(name[1:])
    edges, gv, dv = (P_EDGES, gp, dp) if kind == 'p' else (R_EDGES, np.hypot(gb[:, 0], gb[:, 1]), np.hypot(db[:, 0], db[:, 1]))
    dv = inherit(dv, gv, iou)
    lo, hi = edges[k], edges[k + 1]
    return restrict(g, d, (gv >= lo) & (gv < hi), (dv >= lo) & (dv < hi))


def names_of(target):
    return ['metric', 'all' if target == 'kitti' else 'view25'] + ['p%d' % k for k in range(len(P_EDGES) - 1)] + \
        ['r%d' % k for k in range(len(R_EDGES) - 1)]


def residuals(vs):
    """`metric`'s cars and their best detection at BEV IoU >= 0.3, overall and per point bin."""
    off, rows, n = _G['official'], [], []
    for g, d, gb, db, gp, dp, iou in vs:
        valid = np.array(off.clean_data(g, d, 0, 1)[1])[:len(gb)] == 0
        for j in np.flatnonzero(valid):
            n.append(gp[j])
            if len(db) == 0 or iou[:, j].max() < 0.3:
                continue
            i = iou[:, j].argmax()
            c, s = np.cos(gb[j, 6]), np.sin(gb[j, 6])
            e = db[i, :3] - gb[j, :3]
            r = np.hypot(gb[j, 0], gb[j, 1])
            away = (e[0] * gb[j, 0] + e[1] * gb[j, 1]) / max(r, 0.1)       # + = the detection is farther than the car
            rows.append((gp[j], iou[i, j], *(db[i, 3:6] / gb[j, 3:6]), e[0] * c + e[1] * s, -e[0] * s + e[1] * c, e[2], away))
    n, a = np.array(n), np.array(rows).reshape(-1, 9)
    out = {}
    for name, lo, hi in [('metric', 0, INF)] + [('p%d' % k, P_EDGES[k], P_EDGES[k + 1]) for k in range(len(P_EDGES) - 1)]:
        m, b = np.sum((n >= lo) & (n < hi)), a[(a[:, 0] >= lo) & (a[:, 0] < hi)]
        if m == 0 or len(b) == 0:
            continue
        out[name] = dict(n_gt=int(m), recall03=len(b) / m, recall05=float(np.sum(b[:, 1] > 0.5) / m), recall07=float(np.sum(b[:, 1] > 0.7) / m),
                         iou=float(np.median(b[:, 1])), size_ratio=[float(x) for x in np.median(b[:, 2:5], 0)],
                         abs_lon_lat_z=[float(x) for x in np.median(np.abs(b[:, 5:8]), 0)], dz=float(np.median(b[:, 7])),
                         away=float(np.median(b[:, 8])))
    pts = {'quantiles_points': [float(q) for q in np.percentile(n, [10, 25, 50, 75, 90])]}
    return dict(out, **pts)


def edit_boxes(d, db, gb, iou, how, ratio=None):
    """One frame's detections (KITTI format) with one part of their boxes corrected (module docstring).

    location is the bottom centre in the camera frame (x right, y down, z ahead), dimensions are (l, h, w)."""
    n = len(db)
    if n == 0:
        return d
    new = db.copy()
    if how == 'scaled':
        new[:, 3:6] = db[:, 3:6] / np.asarray(ratio)
    elif iou.shape[1]:
        j = iou.argmax(1)
        m = iou[np.arange(n), j] >= 0.3
        cols = dict(gtsize=[3, 4, 5], gtcentre=[0, 1, 2], gtyaw=[6])[how]
        new[np.ix_(m, cols)] = gb[np.ix_(j[m], cols)]
        if how == 'gtyaw':                                   # keep the detection's own direction along the axis
            flip = np.cos(new[:, 6] - db[:, 6]) < 0
            new[flip, 6] += np.pi
    e = new - db
    d = dict(d)
    d['dimensions'] = np.asarray(d['dimensions'], float) + e[:, [3, 5, 4]]
    d['location'] = np.asarray(d['location'], float) + np.stack([-e[:, 1], -e[:, 2] + e[:, 5] / 2, e[:, 0]], 1)
    d['rotation_y'] = np.asarray(d['rotation_y'], float) - e[:, 6]
    return d


HOWS = ['metric', 'scaled', 'gtsize', 'gtcentre', 'gtyaw']


def _boxes_row(task):
    target, row, seed = task
    vs = views(target, row, seed)
    ratio = residuals(vs)['metric']['size_ratio']
    res = {}
    for how in HOWS:
        dts = [v[1] if how == 'metric' else edit_boxes(v[1], v[3], v[2], v[6], how, ratio) for v in vs]
        res[how] = ap_of([v[0] for v in vs], dts)
        print(target, row, seed, how, res[how], flush=True)
    return dict(target=target, row=row, seed=seed, ap=res, ratio=ratio)


def cmd_boxes(a):
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(a.target, a.out)) as pool:
        out = pool.map(_boxes_row, [(a.target, r, s) for r, s in sorted(JOBS)], chunksize=1)
    json.dump(out, open(Path(a.out) / ('%s_boxes.json' % a.target), 'w'), indent=1)
    d = {(r['row'], r['seed']): r for r in out}
    for iou in ('bev07', '3d07', 'bev05'):
        print('\n  %s %s\n  %-9s | %-13s %-13s %-13s | EQ - A1 (666 / 667)      | R - EQ (666 / 667)' % (a.target, iou, 'boxes', 'A1', 'EQ', 'R'))
        for how in HOWS:
            g = lambda r, s: d[(r, s)]['ap'][how][iou]  # noqa: E731
            eq, re = [[g(x, s) - g(y, s) for s in (666, 667)] for x, y in (('EQ', 'A1'), ('R', 'EQ'))]
            print('  %-9s | %s | %+6.2f (%+6.2f / %+6.2f) | %+6.2f (%+6.2f / %+6.2f)' % (
                how, ' '.join('%6.2f/%6.2f' % (g(r, 666), g(r, 667)) for r in ('A1', 'EQ', 'R')), np.mean(eq), *eq, np.mean(re), *re))


def _score_row(task):
    target, row, seed = task
    vs = views(target, row, seed)
    res = {}
    for name in names_of(target):
        gts, dts = zip(*[selection(target, name, v) for v in vs])
        res[name] = ap_of(gts, dts)
        print(target, row, seed, name, res[name], flush=True)
    return dict(target=target, row=row, seed=seed, ap=res, residuals=residuals(vs), logged=LOGGED[(target, row, seed)])


def cmd_score(a):
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(a.target, a.out)) as pool:
        out = pool.map(_score_row, [(a.target, r, s) for r, s in sorted(JOBS)], chunksize=1)
    json.dump(out, open(Path(a.out) / ('%s_scores.json' % a.target), 'w'), indent=1)
    print('scored', a.target, flush=True)


def label(name):
    if name[0] in 'pr' and name[1:].isdigit():
        e, u = (P_EDGES, 'points') if name[0] == 'p' else (R_EDGES, 'm')
        return '%g-%g %s' % (e[int(name[1:])], e[int(name[1:]) + 1], u)
    return name


def cmd_read(a):
    for t in ('kitti', 'waymo'):
        f = Path(a.out) / ('%s_scores.json' % t)
        if not f.exists():
            print('no', f); continue
        d = {(r['row'], r['seed']): r for r in json.load(open(f))}
        print('\n#### %s' % t)
        for k, r in sorted(d.items()):
            print('  pooled %s %d: BEV %.4f logged %.4f (%+.4f), 3D %.4f logged %.4f' % (
                *k, r['ap']['metric']['bev07'], r['logged'][0], r['ap']['metric']['bev07'] - r['logged'][0], r['ap']['metric']['3d07'], r['logged'][1]))
        total = d[('A1', 666)]['ap']['metric']['n_gt']
        for iou in ('bev07', 'bev05', '3d07', '3d05'):
            print('\n  %s\n  %-18s %7s %6s | %-13s %-13s %-13s | %-24s | %-24s' % (
                iou, 'cars', 'n', 'share', 'A1', 'EQ', 'R', 'EQ - A1 (666 / 667)', 'R - EQ (666 / 667)'))
            for name in names_of(t):
                c = {k: d[k]['ap'][name] for k in d}
                n = c[('A1', 666)]['n_gt']
                if n == 0:
                    print('  %-18s %7d' % (label(name), 0)); continue
                g = lambda r, s: c[(r, s)][iou]  # noqa: E731
                eq = [g('EQ', s) - g('A1', s) for s in (666, 667)]
                re = [g('R', s) - g('EQ', s) for s in (666, 667)]
                print('  %-18s %7d %5.1f%% | %s | %+6.2f (%+6.2f / %+6.2f) | %+6.2f (%+6.2f / %+6.2f)' % (
                    label(name), n, 100.0 * n / total, ' '.join('%6.2f/%6.2f' % (g(r, 666), g(r, 667)) for r in ('A1', 'EQ', 'R')),
                    np.mean(eq), *eq, np.mean(re), *re))
        print('\n  best detection per car (BEV IoU >= 0.3), two-seed means: recall at 0.3 / 0.5 / 0.7, median IoU, size ratio l w h, |lon| |lat| |z| m, dz, away')
        for name in ['metric'] + ['p%d' % k for k in range(len(P_EDGES) - 1)]:
            for r in ('A1', 'EQ', 'R'):
                rs = [d[(r, s)]['residuals'].get(name) for s in (666, 667)]
                if any(x is None for x in rs):
                    continue
                m = lambda f: np.mean([f(x) for x in rs], 0)  # noqa: E731
                print('  %-18s %-2s n %6d | %.3f %.3f %.3f | %.3f | %s | %s | %+.3f | %+.3f' % (
                    label(name), r, rs[0]['n_gt'], m(lambda x: x['recall03']), m(lambda x: x['recall05']), m(lambda x: x['recall07']), m(lambda x: x['iou']),
                    ' '.join('%.3f' % x for x in m(lambda x: np.array(x['size_ratio']))),
                    ' '.join('%.3f' % x for x in m(lambda x: np.array(x['abs_lon_lat_z']))), m(lambda x: x['dz']), m(lambda x: x['away'])))
        print('  points per counted car, percentiles 10 / 25 / 50 / 75 / 90:', d[('A1', 666)]['residuals']['quantiles_points'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    for c in ('count', 'score', 'boxes'):
        q = s.add_parser(c); q.add_argument('target', choices=['kitti', 'waymo']); q.add_argument('out'); q.add_argument('--workers', type=int, default=6)
    s.add_parser('read').add_argument('out')
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dict(count=cmd_count, score=cmd_score, boxes=cmd_boxes, read=cmd_read)[a.cmd](a)


if __name__ == '__main__':
    main()
