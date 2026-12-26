"""Car and pedestrian factor terms by the points of the evaluating sensor in each object (experiments_md
episodes/20261219_03; ANALYSIS, reads target labels). No model runs here.

Detection: the eight rows of 20261212_03 step 3 (seed 666), their stored predictions on their own sensor's val.
Segmentation: the 24 S3 checkpoints (three seeds), their per-point predictions stored by pcseg_dump_predictions.py.
Frames: the 1,200 val frames with point labels. Objects: Car and Pedestrian ground truth under rule A (centre within
75 m, at least one point of the evaluating sensor) inside PandarGT's 60 deg cone. n = points of the evaluating sensor in
the box. Bins of n: [1, 10), [10, 40), [40, 160), [160, inf), fixed before any number.

  detection     BEV AP_R40 per bin: ground truth outside the bin is ignored (occluded 3, so a prediction matched to it
                is neither TP nor FP); a prediction of the class stays if its own count lies in the bin or it overlaps
                an in-bin object of the class at the AP's IoU (BEV; Car 0.7, Pedestrian 0.5), and is removed otherwise.
                One bin [1, inf) is rule A's AP itself (check 1).
  segmentation  per-object recall: of the points in the box labelled the class (car, pedestrian), the share the model
                predicts as the class, averaged over the bin's objects, x100. Objects without such a point are left out.
Terms are reference - arm (a1, a2 against R_gt; b1 against b0; a3, a4 against R_64). Readings: 20261219_03 §5.
Listed, not read: the same measures by centre distance, [0, 20), [20, 40), [40, 75] m.
--same_density (20261226_02 §3, segmentation only): the three b0d seeds beside the 24 checkpoints, and b1's term split
into its two parts, b0 - b0d (density inside the render) and b0d - b1 (scan pattern at one density). The 24 runs must
come back exactly as in the first reading, and the two parts must add up to b1's term.

    python3 analysis/pcseg_points_terms.py --part det --out det.json
    python3 analysis/pcseg_points_terms.py --part seg --pred_root /home/koyama/data/pcseg/pred_pts --out seg.json
    python3 analysis/pcseg_points_terms.py --read det.json seg.json --out readings.json
    python3 analysis/pcseg_points_terms.py --part dump_list|seg --same_density --s3_file <s3 readings with b0d> --out ...
CPU only, from <worktree>/tools.
"""
import argparse
import copy
import json
import os
import pickle
import re
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

BINS = ((1, 10), (10, 40), (40, 160), (160, None))           # points of the evaluating sensor in the box
RANGES = ((0, 20), (20, 40), (40, None))                     # centre distance, m; rule A ends at 75 m
MIN_OBJECTS = 50                                              # a bin is read only with this many objects of the class
BAR = 2.0
SAME = 0.005                                                  # AP: one bin [1, inf) against 20261212_03's reading
ALIGN_MIN = 0.7                                               # check 3
IOU = {'Car': 0.7, 'Pedestrian': 0.5}
SEG_CLASS = {'Car': 'car', 'Pedestrian': 'pedestrian'}
ALIGN = {'Car': ('car', 'truck'), 'Pedestrian': ('pedestrian',)}
DEVICE = {'R_gt': 1, 'a1': 1, 'a2': 1, 'b0': 1, 'b1': 1, 'R_64': 0, 'a3': 0, 'a4': 0}   # 1 PandarGT, 0 Pandar64
TERMS = {'a1': 'R_gt', 'a2': 'R_gt', 'b1': 'b0', 'a3': 'R_64', 'a4': 'R_64'}
SAME_DENSITY_ROWS = {'b0d': 1}                               # row -> its sensor; segmentation only
SAME_DENSITY = {'b0-b0d': ('b0d', 'b0'), 'b0d-b1': ('b1', 'b0d')}       # term -> (swapped row, reference)
SEEDS = ('s666', 's667', 's668')
SEG_CFG = {0: 'cfgs/pcseg/spunet-pandaset64.yaml', 1: 'cfgs/pcseg/spunet-pandasetgt.yaml'}
DET_FILE = '/home/koyama/data/pcseg/xtask/det_terms_s666.json'
S3_FILE = '/home/koyama/data/pcseg/s3_readings/s3_all_cf83b1f.json'
SEG_FIRST = '/home/koyama/data/pcseg/pred_pts/seg_points_s3.json'       # the first reading's segmentation part (41285)
GT = '/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev%d.pkl'
FRAMES = 1200


# --- pure helpers (tests/test_pcseg_points_terms.py) ----------------------------------------------------------------

def seg_rows(same_density=False):
    """Segmentation row -> the sensor it is scored on."""
    return dict(DEVICE, **(SAME_DENSITY_ROWS if same_density else {}))


def pairs(same_density=False):
    """Term -> (swapped row, reference). A term is reference - swapped row."""
    out = {t: (t, ref) for t, ref in TERMS.items()}
    if same_density:
        out.update(SAME_DENSITY)
    return out


def parts_add_up(terms, tol=1e-9):
    """terms: {term: numbers}. The two same-density parts add up to b1's term, number by number (None = no object, then
    in all three). Raises otherwise."""
    a, b, whole = terms['b0-b0d'], terms['b0d-b1'], terms['b1']
    if not len(a) == len(b) == len(whole):
        raise ValueError('terms of different length')
    for x, y, z in zip(a, b, whole):
        if (x is None, y is None) != (z is None, z is None) or (z is not None and abs(x + y - z) > tol):
            raise RuntimeError('b0 - b0d and b0d - b1 do not add up to b0 - b1: %s + %s, %s' % (x, y, z))


def same_as_first(first, now):
    """The first reading's runs and objects come back exactly. Returns the names that differ or are missing."""
    bad = ['run ' + r for r, v in first['runs'].items() if now['runs'].get(r) != v]
    return bad + ['objects ' + o for o, v in first['objects'].items() if now['objects'].get(o) != v]


def bin_of(values, bins):
    """Index of the bin holding each value, -1 outside every bin. A bin is [lo, hi), hi None = open."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, -1, dtype=np.int64)
    for k, (lo, hi) in enumerate(bins):
        out[(v >= lo) if hi is None else (v >= lo) & (v < hi)] = k
    return out


def keep_predictions(own_in_bin, iou, thr):
    """own_in_bin (P,) bool; iou (P, G) BEV IoU with the bin's objects of the class. A prediction stays if its own count
    lies in the bin or it overlaps one of them at thr."""
    own_in_bin = np.asarray(own_in_bin, bool)
    iou = np.asarray(iou, dtype=np.float64)
    if iou.ndim != 2 or iou.shape[0] != len(own_in_bin):
        raise ValueError('iou %s for %d predictions' % (iou.shape, len(own_in_bin)))
    hit = iou.max(1) >= thr if iou.shape[1] else np.zeros(len(own_in_bin), bool)
    return own_in_bin | hit


def object_points(inside, labels, preds, cls_id):
    """inside (B, N) bool; labels, preds (N,). Per box: points labelled cls_id, and of them points predicted cls_id."""
    inside = np.asarray(inside, bool).reshape(-1, len(labels))
    lab = inside & (np.asarray(labels) == cls_id)[None]
    return lab.sum(1), (lab & (np.asarray(preds) == cls_id)[None]).sum(1)


def mean_recall(labelled, hits):
    """x100 mean of hits / labelled over the objects with a labelled point; (value or None, objects)."""
    labelled, hits = np.asarray(labelled), np.asarray(hits)
    m = labelled > 0
    return (float(100 * np.mean(hits[m] / labelled[m])) if m.any() else None), int(m.sum())


def readable(values):
    """One run: |x| >= BAR. Several (seeds): |mean| >= BAR and every sign the mean's. Returns (mean, readable)."""
    v = [x for x in values if x is not None]
    if len(v) != len(values) or not v:
        return None, False
    m = float(np.mean(v))
    return m, abs(m) >= BAR and all(np.sign(x) == np.sign(m) for x in v)


def class_difference(per_bin, overall):
    """20261219_03 §5, the main reading of one task and factor.
    per_bin: [(pedestrian terms, car terms, both classes have >= MIN_OBJECTS)] per bin, each a list over runs;
    overall: (pedestrian terms, car terms) over all objects."""
    shared = [(p, c) for p, c, ok in per_bin if ok]
    if not shared:
        return 'cannot be read', []
    diffs = []
    for p, c in shared:
        m, ok = readable([None if a is None or b is None else a - b for a, b in zip(p, c)])
        diffs.append((m, ok))
    up = any(ok and m >= BAR for m, ok in diffs)
    down = any(ok and m <= -BAR for m, ok in diffs)
    if up and down:
        return 'the direction differs between bins', diffs
    if up:
        return 'pedestrians lose more at the same points: points alone do not explain it', diffs
    if down:
        return 'cars lose more at the same points', diffs
    if any(m is None or abs(m) >= BAR for m, _ in diffs):
        return 'unclear (a shared bin differs by 2 or more without one sign)', diffs
    m, ok = readable([None if a is None or b is None else a - b for a, b in zip(*overall)])
    if ok and m >= BAR:
        return 'the class difference is explained by the points per object', diffs
    if ok and m <= -BAR:
        return 'the class difference (cars lose more) is explained by the points per object', diffs
    return 'no class difference is shown', diffs


def sparse_dense(per_bin):
    """Second reading: the sparsest read bin's term - the densest's. per_bin: [(terms over runs, read?)]."""
    read = [t for t, ok in per_bin if ok]
    if len(read) < 2:
        return 'not read (fewer than two bins)', None
    m, ok = readable([None if a is None or b is None else a - b for a, b in zip(read[0], read[-1])])
    if ok and m >= BAR:
        return 'concentrated in sparse objects', m
    if ok and m <= -BAR:
        return 'concentrated in dense objects', m
    return 'no change with the points is shown', m


# --- data -------------------------------------------------------------------------------------------------------------

def det_result(row, files):
    """The detection row's stored predictions, found and checked as 20261212_03's reading found them (its own config,
    115 epochs, one evaluation at epoch 115: <files>/eval/epoch_115/result.pkl)."""
    import pcseg_xtask_read as X
    return X.check_row(row, files)[0]


def is_class(names, cls, mapping):
    return np.array([mapping.get(n, n) == cls for n in names], dtype=bool)


def object_mask(g, cls, mapping, radius, fov_mask):
    """Rule A and PandarGT's cone, one class."""
    b = g['gt_boxes']
    if not len(b):
        return np.zeros(0, bool)
    m = is_class(g['gt_names'], cls, mapping) & (np.hypot(b[:, 0], b[:, 1]) <= radius) & (g['n_pts'] >= 1)
    return m & np.asarray(fov_mask(b, 60.0, 0.0), bool)


def setup(devices=(0, 1)):
    """Infos, GT caches and the labelled frames per device, in the order 20261212_03 read them."""
    import logging
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    from pcseg.pandaset_seg import has_semseg
    out = {}
    for dev in devices:
        cfg = EasyDict()
        cfg_from_yaml_file('cfgs/pcseg/xtask/p1x-64.yaml', cfg)
        cfg.DATA_CONFIG_TAR.LIDAR_DEVICE = dev
        log = logging.getLogger('points_terms')
        log.addHandler(logging.NullHandler())
        ds = PandasetDataset(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, training=False, logger=log)
        gts = pickle.load(open(GT % dev, 'rb'))
        infos = ds.pandaset_infos
        if len(gts) != len(infos) or any(g['frame_idx'] != f['frame_idx'] for g, f in zip(gts, infos)):
            raise ValueError('GT cache and infos out of order, device %d' % dev)
        seq_of = [str(i['sequence']).zfill(3) for i in infos]
        root = os.path.join(str(ds.root_path), 'dataset')
        use = [i for i, s in enumerate(seq_of) if has_semseg(root, s)]
        if len(use) != FRAMES:
            raise RuntimeError('device %d: %d labelled frames, expected %d' % (dev, len(use), FRAMES))
        out[dev] = {'gts': gts, 'infos': infos, 'seq_of': seq_of, 'root': root, 'use': use}
    return out


def frames(dev, s):
    """Yield (index, points [N, 4], raw labels) of the labelled frames, as pcseg reads them (= ST3D's reader)."""
    from pcseg.pandaset_seg import load_poses, read_frame
    poses = {}
    for i in s['use']:
        q, f = s['seq_of'][i], int(s['infos'][i]['frame_idx'])
        if q not in poses:
            poses[q] = load_poses(s['root'], q)
        pts, raw, _ = read_frame(s['root'], q, f, dev, poses[q][f])
        yield i, pts, raw, '%s/%02d' % (q, f)


def score_binned(gts, dets, cls, official, gt_value=None, det_value=None, lo=None, hi=None):
    """pandaset_eval_protocols.score(cone=True, 'rule_A') with one bin: ground truth whose value lies outside [lo, hi)
    is ignored, a prediction of the class stays if its own value lies inside or it overlaps an in-bin object of the
    class at the AP's IoU. gt_value / det_value: per frame arrays aligned with gt_boxes / boxes_lidar, or None (no bin).
    Returns (BEV, 3D) AP_R40 and the in-bin objects of the class."""
    import pandaset_eval_protocols as P
    from pcdet.datasets.kitti import kitti_utils
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu
    binned = gt_value is not None
    bins = ((lo, hi),)
    g_annos, d_annos, n_obj = [], [], 0
    for j, (f, d) in enumerate(zip(gts, dets)):
        assert d['frame_id'] == f['frame_idx'], 'prediction and GT lists are not in the same order'
        g = {'gt_boxes': f['gt_boxes'].copy(), 'gt_names': f['gt_names'].copy()}
        gv = np.asarray(gt_value[j]) if binned else np.zeros(len(g['gt_boxes']))
        d = {k: copy.deepcopy(d[k]) for k in ('boxes_lidar', 'name', 'score')}
        dv = np.asarray(det_value[j]) if binned else np.zeros(len(d['boxes_lidar']))
        keep = (np.hypot(g['gt_boxes'][:, 0], g['gt_boxes'][:, 1]) <= P.RADIUS) & (f['n_pts'] >= 1)
        g = {k: v[keep] for k, v in g.items()}
        gv = gv[keep]
        dk = np.hypot(d['boxes_lidar'][:, 0], d['boxes_lidar'][:, 1]) <= P.RADIUS
        d = {k: v[dk] for k, v in d.items()}
        dv = dv[dk]
        gm = fov_mask(g['gt_boxes'], 60.0, 0.0) if len(g['gt_boxes']) else np.zeros(0, bool)
        g = {k: v[gm] for k, v in g.items()}
        gv = gv[np.asarray(gm, bool)]
        dm = fov_mask(d['boxes_lidar'], 60.0, 0.0) if len(d['boxes_lidar']) else np.zeros(0, bool)
        d = {k: v[dm] for k, v in d.items()}
        dv = dv[np.asarray(dm, bool)]
        ign = np.zeros(len(g['gt_boxes']), bool)
        if binned:
            inside = bin_of(gv, bins) == 0
            ign = ~inside
            own = is_class(g['gt_names'], cls, P.MAP) & inside
            dc = is_class(d['name'], cls, P.MAP)
            if dc.any():
                iou = (boxes_bev_iou_cpu(d['boxes_lidar'][dc][:, :7].astype(np.float32),
                                         g['gt_boxes'][own][:, :7].astype(np.float32))
                       if own.any() else np.zeros((int(dc.sum()), 0)))
                stay = np.ones(len(dc), bool)
                stay[dc] = keep_predictions(bin_of(dv[dc], bins) == 0, iou, IOU[cls])
                d = {k: v[stay] for k, v in d.items()}
            n_obj += int(own.sum())
        else:
            n_obj += int(is_class(g['gt_names'], cls, P.MAP).sum())
        g['ignore'] = ign
        g_annos.append(g)
        d_annos.append(d)
    kitti_utils.transform_annotations_to_kitti_format(d_annos, map_name_to_kitti=P.MAP)
    kitti_utils.transform_annotations_to_kitti_format(g_annos, map_name_to_kitti=P.MAP, info_with_fakelidar=False)
    for g in g_annos:
        g['occluded'] = np.where(g.pop('ignore'), 3, 0)
    _, ap = official.get_official_eval_result(g_annos, d_annos, [cls])
    return [float(ap['%s_bev/moderate_R40' % cls]), float(ap['%s_3d/moderate_R40' % cls])], n_obj


# --- parts ------------------------------------------------------------------------------------------------------------

def part_det(a):
    from kitti_eval_cpu import load_official_eval
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    det = json.load(open(DET_FILE))
    official = load_official_eval()
    S = setup()
    out = {'inputs': {r: det['rows'][r]['files'] for r in DEVICE}, 'bins': BINS, 'ranges': RANGES, 'rows': {},
           'checks': {}}
    for dev in (0, 1):
        s = S[dev]
        rows = [r for r in DEVICE if DEVICE[r] == dev]
        preds = {}
        for r in rows:
            p = pickle.load(open(det_result(r, det['rows'][r]['files']), 'rb'))
            if len(p) != len(s['gts']) or any(x['frame_id'] != g['frame_idx'] for x, g in zip(p, s['gts'])):
                raise ValueError('%s: predictions not in the GT order' % r)
            preds[r] = p
        counts = {r: {} for r in rows}
        mismatch = 0
        for i, pts, _, _ in frames(dev, s):
            g = s['gts'][i]
            gb = g['gt_boxes'][:, :7].astype(np.float32)
            if len(gb):
                mismatch += int(np.abs(np.asarray(points_in_boxes_cpu(pts[:, :3], gb)).sum(1) - g['n_pts']).sum())
            for r in rows:
                b = preds[r][i]['boxes_lidar'][:, :7].astype(np.float32)
                counts[r][i] = np.asarray(points_in_boxes_cpu(pts[:, :3], b)).sum(1) if len(b) else np.zeros(0)
        out['checks']['points_in_gt_mismatch_dev%d' % dev] = mismatch       # against the cache's own counts: 0
        use = s['use']
        gts = [s['gts'][i] for i in use]
        gdist = [np.hypot(g['gt_boxes'][:, 0], g['gt_boxes'][:, 1]) for g in gts]
        for r in rows:
            d = [preds[r][i] for i in use]
            ddist = [np.hypot(x['boxes_lidar'][:, 0], x['boxes_lidar'][:, 1]) for x in d]
            res = {}
            for cls in IOU:
                one, n = score_binned(gts, d, cls, official)
                res[cls] = {'all': {'ap': one, 'objects': n}, 'bins': [], 'ranges': []}
                for lo, hi in BINS:
                    ap, n = score_binned(gts, d, cls, official, [g['n_pts'] for g in gts], [counts[r][i] for i in use],
                                         lo, hi)
                    res[cls]['bins'].append({'ap': ap, 'objects': n})
                for lo, hi in RANGES:
                    ap, n = score_binned(gts, d, cls, official, gdist, ddist, lo, hi)
                    res[cls]['ranges'].append({'ap': ap, 'objects': n})
                ref = det['rows'][r]['ap']['labelled'][cls]
                out['checks']['%s/%s one bin - 20261212_03' % (r, cls)] = [one[k] - ref[k] for k in (0, 1)]
            out['rows'][r] = res
            print(r, json.dumps({c: res[c]['all'] for c in res}), flush=True)
    bad = [k for k, v in out['checks'].items() if isinstance(v, list) and max(abs(x) for x in v) > SAME]
    bad += [k for k, v in out['checks'].items() if k.startswith('points_in_gt') and v]
    out['checks_passed'] = not bad
    json.dump(out, open(a.out, 'w'), indent=1)
    if bad:
        raise SystemExit('checks failed: %s' % bad)


def s3_checkpoints(s3_file=S3_FILE, same_density=False):
    """(row, seed) -> (checkpoint, config, the evaluation directory the dump is checked against)."""
    d = json.load(open(s3_file))
    rows, out = seg_rows(same_density), {}
    for k, v in d['inputs'].items():
        t = k.replace('/home/koyama/data/pcseg/test_seg/', '')
        m = re.match(r'p1_cross_391(_s66\d)?/model_(gt|64)_on_pandaset(gt|64)$', t)
        if m and m.group(2) == m.group(3):
            out[('R_' + m.group(2), (m.group(1) or '_s666')[1:])] = (v['ckpt'], v['cfg_file'], k)
            continue
        m = (re.match(r's3_(a1|a2|b0|b1|b0d)_(s66\d)/spunet-pandasetgt$', t)
             or re.match(r's3_(a3|a4)_(s66\d)/spunet-pandaset64$', t))
        if m and m.group(1) in rows:
            out[(m.group(1), m.group(2))] = (v['ckpt'], v['cfg_file'], k)
    want = {(r, s) for r in rows for s in SEEDS}
    if set(out) != want:
        raise ValueError('S3 checkpoints: missing %s, extra %s' % (sorted(want - set(out)), sorted(set(out) - want)))
    for (r, _), (_, cfg, _) in out.items():
        if cfg != SEG_CFG[rows[r]]:
            raise ValueError('%s: config %s, expected %s' % (r, cfg, SEG_CFG[rows[r]]))
    return out


def dump_list(a):
    """The dump job's input: name, checkpoint, its recorded evaluation (shard json), config. With --same_density only the
    rows that the first dump (41284) did not store."""
    rows = []
    for (r, s), (ckpt, cfg, ev) in sorted(s3_checkpoints(a.s3_file, a.same_density).items()):
        if a.same_density and r not in SAME_DENSITY_ROWS:
            continue
        shard = os.path.join(ev, 'shard_000_of_001.json')
        if not os.path.exists(ckpt) or not os.path.exists(shard):
            raise FileNotFoundError(ckpt if not os.path.exists(ckpt) else shard)
        rows.append('%s_%s\t%s\t%s\t%s' % (r, s, ckpt, shard, cfg))
    open(a.out, 'w').write('\n'.join(rows) + '\n')
    print('%d checkpoints -> %s' % (len(rows), a.out))


def part_seg(a):
    import pandaset_eval_protocols as P
    import train_seg
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from pcseg.class_map import build_class_map
    from pcseg_dump_predictions import frame_file
    ckpts = s3_checkpoints(a.s3_file, a.same_density)
    device = seg_rows(a.same_density)
    S = setup()
    out = {'inputs': {'%s_%s' % k: v[0] for k, v in sorted(ckpts.items())}, 'pred_root': a.pred_root, 'bins': BINS,
           'ranges': RANGES, 'runs': {}, 'objects': {}, 'checks': {}, 's3_file': a.s3_file,
           'same_density': a.same_density}
    for dev in (0, 1):
        s = S[dev]
        cmap = build_class_map(train_seg.load_cfg(SEG_CFG[dev]).DATA.CLASS_MAP)
        ids = {c: cmap.names.index(SEG_CLASS[c]) for c in SEG_CLASS}
        align_ids = {c: [cmap.names.index(n) for n in ALIGN[c]] for c in ALIGN}
        runs = sorted('%s_%s' % k for k in ckpts if device[k[0]] == dev)
        for run in runs:
            n = len([x for x in os.listdir(os.path.join(a.pred_root, run)) if x.endswith('.npy')])
            if n != FRAMES:
                raise RuntimeError('%s: %d stored frames, expected %d' % (run, n, FRAMES))
        acc = {run: {c: {'labelled': [], 'hits': []} for c in ids} for run in runs}
        obj = {c: {'n_pts': [], 'dist': []} for c in ids}
        align = {c: [0, 0] for c in ids}
        for i, pts, raw, key in frames(dev, s):
            lab = cmap(raw)
            g = s['gts'][i]
            preds = {}
            for run in runs:
                p = np.load(os.path.join(a.pred_root, run, frame_file(key))).astype(np.int64)
                if len(p) != len(pts):
                    raise ValueError('%s %s: %d predictions for %d points' % (run, key, len(p), len(pts)))
                preds[run] = p
            for c in ids:
                m = object_mask(g, c, P.MAP, P.RADIUS, fov_mask)
                if not m.any():
                    continue
                b = g['gt_boxes'][m][:, :7].astype(np.float32)
                inside = np.asarray(points_in_boxes_cpu(pts[:, :3], b), bool)
                align[c][0] += int((inside & np.isin(lab, align_ids[c])[None]).sum())
                align[c][1] += int(inside.sum())
                obj[c]['n_pts'].extend(g['n_pts'][m].tolist())
                obj[c]['dist'].extend(np.hypot(b[:, 0], b[:, 1]).tolist())
                for run in runs:
                    labelled, hits = object_points(inside, lab, preds[run], ids[c])
                    acc[run][c]['labelled'].extend(labelled.tolist())
                    acc[run][c]['hits'].extend(hits.tolist())
        for c in ids:
            out['checks']['align_dev%d_%s' % (dev, c)] = align[c][0] / max(align[c][1], 1)
            out['objects']['dev%d_%s' % (dev, c)] = obj[c]
        for run in runs:
            out['runs'][run] = acc[run]
        print('device %d: %d runs, objects %s, alignment %s' % (
            dev, len(runs), {c: len(obj[c]['n_pts']) for c in ids},
            {c: round(out['checks']['align_dev%d_%s' % (dev, c)], 3) for c in ids}), flush=True)
    bad = [k for k, v in out['checks'].items() if k.startswith('align') and v < ALIGN_MIN]
    if a.same_density:
        out['checks']['differs_from_the_first_reading'] = same_as_first(json.load(open(SEG_FIRST)), out)
        bad += out['checks']['differs_from_the_first_reading']
    out['checks_passed'] = not bad
    json.dump(out, open(a.out, 'w'))
    if bad:
        raise SystemExit('checks failed: %s' % bad)


# --- reading ----------------------------------------------------------------------------------------------------------

def seg_bins(seg, run, cls, dev, edges, key):
    o = seg['objects']['dev%d_%s' % (dev, cls)]
    k = bin_of(o[key], edges)
    lab, hit = np.asarray(seg['runs'][run][cls]['labelled']), np.asarray(seg['runs'][run][cls]['hits'])
    if len(k) != len(lab):
        raise ValueError('%s %s: %d objects against %d' % (run, cls, len(lab), len(k)))
    return [mean_recall(lab[k == j], hit[k == j]) for j in range(len(edges))], mean_recall(lab, hit)


def read(a):
    det, seg = json.load(open(a.read[0])), json.load(open(a.read[1]))
    if not det.get('checks_passed') or not seg.get('checks_passed'):
        raise SystemExit('a part did not pass its checks')
    out = {'checks': {'det': det['checks'], 'seg': seg['checks']}, 'detection': {}, 'segmentation': {}, 'readings': {}}
    same_density = bool(seg.get('same_density', False))
    device = seg_rows(same_density)
    for what, edges, key in (('points', BINS, 'bins'), ('range', RANGES, 'ranges')):
        for name, (t, ref) in pairs(same_density).items():
            dev = device[t]
            for task in ('segmentation',) if name in SAME_DENSITY else ('detection', 'segmentation'):
                cell = {}
                for cls in IOU:
                    if task == 'detection':
                        r, x = det['rows'][ref][cls], det['rows'][t][cls]
                        terms = [[r[key][j]['ap'][0] - x[key][j]['ap'][0]] for j in range(len(edges))]
                        counts = [r[key][j]['objects'] for j in range(len(edges))]
                        overall = [r['all']['ap'][0] - x['all']['ap'][0]]
                        values = {'reference': [r[key][j]['ap'][0] for j in range(len(edges))],
                                  'arm': [x[key][j]['ap'][0] for j in range(len(edges))]}
                    else:
                        terms, overall, values = [[] for _ in edges], [], {'reference': [], 'arm': []}
                        okey = 'n_pts' if what == 'points' else 'dist'
                        for sd in SEEDS:
                            rb, ra = seg_bins(seg, '%s_%s' % (ref, sd), cls, dev, edges, okey)
                            xb, xa = seg_bins(seg, '%s_%s' % (t, sd), cls, dev, edges, okey)
                            for j in range(len(edges)):
                                terms[j].append(None if rb[j][0] is None or xb[j][0] is None else rb[j][0] - xb[j][0])
                            overall.append(ra[0] - xa[0])
                            values['reference'].append([v for v, _ in rb])
                            values['arm'].append([v for v, _ in xb])
                        counts = [rb[j][1] for j in range(len(edges))]
                    cell[cls] = {'terms': terms, 'objects': counts, 'overall': overall, 'values': values,
                                 'read_bins': [n >= MIN_OBJECTS for n in counts]}
                out[task].setdefault(what, {})[name] = cell
                if what != 'points':
                    continue
                ped, car = cell['Pedestrian'], cell['Car']
                per_bin = [(ped['terms'][j], car['terms'][j], ped['read_bins'][j] and car['read_bins'][j])
                           for j in range(len(edges))]
                word, diffs = class_difference(per_bin, (cell['Pedestrian']['overall'], cell['Car']['overall']))
                second = {cls: sparse_dense([(cell[cls]['terms'][j], cell[cls]['read_bins'][j])
                                             for j in range(len(edges))]) for cls in IOU}
                out['readings'].setdefault(task, {})[name] = {
                    'class_difference': word, 'shared_bin_differences': diffs,
                    'overall_difference': readable([a - b for a, b in zip(cell['Pedestrian']['overall'],
                                                                          cell['Car']['overall'])]),
                    'sparse_minus_dense': {c: {'reading': w, 'value': v} for c, (w, v) in second.items()},
                    'terms_read': {cls: [readable(cell[cls]['terms'][j]) if cell[cls]['read_bins'][j] else None
                                         for j in range(len(edges))] for cls in IOU}}
        if same_density:
            v = out['segmentation'][what]
            for cls in IOU:
                parts_add_up({n: v[n][cls]['overall'] for n in ('b0-b0d', 'b0d-b1', 'b1')})
                for j in range(len(edges)):
                    parts_add_up({n: v[n][cls]['terms'][j] for n in ('b0-b0d', 'b0d-b1', 'b1')})
    for task, v in out['readings'].items():
        for t, r in v.items():
            print('%-12s %-6s %s | sparse - dense: %s' % (task, t, r['class_difference'],
                                                          {c: r['sparse_minus_dense'][c]['reading'] for c in IOU}))
    json.dump(out, open(a.out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=('det', 'seg', 'dump_list'))
    ap.add_argument('--pred_root', default='/home/koyama/data/pcseg/pred_pts')
    ap.add_argument('--read', nargs=2, metavar=('DET_JSON', 'SEG_JSON'))
    ap.add_argument('--s3_file', default=S3_FILE, help='s3 readings that list the checkpoints')
    ap.add_argument('--same_density', action='store_true', help='with b0d; --read takes it from SEG_JSON')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if bool(a.part) == bool(a.read):
        raise SystemExit('give --part or --read')
    if a.same_density and a.part not in ('seg', 'dump_list'):
        raise SystemExit('--same_density is for --part seg and --part dump_list: detection has no b0d')
    os.chdir(TOOLS)
    if a.read:
        read(a)
    else:
        {'det': part_det, 'seg': part_seg, 'dump_list': dump_list}[a.part](a)


if __name__ == '__main__':
    main()
