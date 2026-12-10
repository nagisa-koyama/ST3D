"""Does segmentation know something on the target that the detector does not? (experiments_md episodes/20261210_01 part
B; ANALYSIS, reads target labels.) PandaSet, Pandar64 -> PandarGT, on the val sequences that carry point labels.

Inputs: a detector's stored predictions on PandarGT val (result.pkl), and per-point predictions of segmentation models
on the same clouds (pcseg_dump_predictions.py). No model runs here.

For every predicted box and every ground-truth box it counts the PandarGT points inside and how many of them a labeller
calls the box's class (`car`, `pedestrian`; primary) or a class of its group (any vehicle; pedestrian or two-wheeler;
secondary). Labellers: each segmentation model, and the point annotations themselves (`labels`, the ceiling of this use of
segmentation). Car is the primary class, Pedestrian is reported beside.

  filter    a predicted box that holds at least one point and whose share of its class is below 0.5 is removed; a box
            without points stays. AP_R40, rule A in the 60 deg cone, BEV and 3D, before and after.
  misses    ground-truth objects (rule A, in the cone) by the best BEV IoU with ANY stored detection of the class: not
            found (< 0.1), poorly placed, loose, found (Car 0.5 / 0.7, Pedestrian 0.25 / 0.5, the last being the AP's
            IoU). Of the objects not found, `recoverable` are those with at least 5 points of which a labeller calls at
            least half the object's class.

    python3 analysis/pcseg_det_complementarity.py --row s666 <result.pkl> --row s667 <result.pkl> \
        --seg mapped_s666 <dump dir> [...] --out <json> [--max_frames N]
CPU only, from <worktree>/tools.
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

CLASSES = {   # detection class: (its segmentation class, the group, the bin edges of the best BEV IoU)
    'Car': ('car', ('car', 'truck', 'bus', 'other_vehicle'), (0.1, 0.5, 0.7)),
    'Pedestrian': ('pedestrian', ('pedestrian', 'bicycle', 'motorcycle'), (0.1, 0.25, 0.5)),
}
BINS = ('not_found', 'poorly_placed', 'loose', 'found')
SHARE, MIN_POINTS = 0.5, 5


def box_shares(inside, labels, own, group):
    """inside (boxes, points) bool; labels (points,) class ids (-1 ignored). Returns the points, the points of class
    `own` and the points of the classes `group` per box. An ignored point counts as a point but as no class."""
    inside = np.asarray(inside, bool)
    return (inside.sum(1), (inside & (labels == own)[None]).sum(1), (inside & np.isin(labels, group)[None]).sum(1))


def keep_after_filter(points, hits):
    """The declared filter: remove a box that holds a point and whose share is below SHARE."""
    return (points == 0) | (hits >= SHARE * points)


def miss_bin(iou, edges):
    return BINS[sum(iou >= e for e in edges)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', nargs=2, action='append', required=True, metavar=('LABEL', 'RESULT_PKL'))
    ap.add_argument('--seg', nargs=2, action='append', default=[], metavar=('LABEL', 'DUMP_DIR'))
    ap.add_argument('--gt_cache', default='/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev1.pkl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_frames', type=int, default=None, help='quick check only')
    a = ap.parse_args()
    os.chdir(TOOLS)
    import logging
    import pandaset_eval_protocols as P
    import train_seg
    from easydict import EasyDict
    from kitti_eval_cpu import load_official_eval
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset, fov_mask
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from pcseg.class_map import build_class_map
    from pcseg.pandaset_seg import has_semseg, load_poses, read_frame
    from pcseg_dump_predictions import frame_file

    scfg = train_seg.load_cfg('cfgs/pcseg/spunet-pandasetgt.yaml')
    cmap = build_class_map(scfg.DATA.CLASS_MAP)
    ids = {c: (cmap.names.index(own), [cmap.names.index(n) for n in group]) for c, (own, group, _) in CLASSES.items()}
    root = scfg.DATA.ROOT
    cfg = EasyDict()
    cfg_from_yaml_file('cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml', cfg)
    dcfg = cfg.DATA_CONFIG_TAR
    dcfg.LIDAR_DEVICE = 1
    log = logging.getLogger('complementarity')
    log.addHandler(logging.NullHandler())
    infos = PandasetDataset(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, training=False, logger=log).pandaset_infos
    gts = pickle.load(open(a.gt_cache, 'rb'))
    rows = {k: pickle.load(open(p, 'rb')) for k, p in a.row}
    for k, d in rows.items():
        if not len(d) == len(gts) == len(infos):
            raise ValueError('%s: %d frames of predictions, %d of GT, %d infos' % (k, len(d), len(gts), len(infos)))
    segs = dict(a.seg)
    labellers = ['labels'] + list(segs)
    seq_of = [str(i['sequence']).zfill(3) for i in infos]
    use = [i for i in range(len(infos)) if has_semseg(root, seq_of[i])]
    if a.max_frames:
        use = use[::max(1, len(use) // a.max_frames)][:a.max_frames]
    official = load_official_eval()
    out = {'inputs': {'rows': dict(a.row), 'segs': segs}, 'frames_all': len(infos), 'frames_used': len(use),
           'sequences': sorted({seq_of[i] for i in use}), 'rows': {}}

    def is_class(names, cls):
        return np.array([P.MAP.get(n, n) == cls for n in names], dtype=bool)

    def shares(ins, lab):
        return {(c, k): box_shares(ins, v, *ids[c]) for c in CLASSES for k, v in lab.items()}

    poses, per_frame, point_check = {}, {}, 0
    for i in use:
        s, f = seq_of[i], int(infos[i]['frame_idx'])
        if s not in poses:
            poses[s] = load_poses(root, s)
        pts, raw, _ = read_frame(root, s, f, 1, poses[s][f])
        lab = {'labels': cmap(raw)}
        for k, d in segs.items():
            p = np.load(os.path.join(d, frame_file('%s/%02d' % (s, f)))).astype(np.int64)
            if len(p) != len(pts):
                raise ValueError('%s %s/%02d: %d predictions for %d points' % (k, s, f, len(p), len(pts)))
            lab[k] = p
        g = gts[i]
        if g['frame_idx'] != infos[i]['frame_idx']:
            raise ValueError('GT cache and infos out of order at %d' % i)
        gb = g['gt_boxes'][:, :7].astype(np.float32)
        ins = points_in_boxes_cpu(pts[:, :3], gb) if len(gb) else np.zeros((0, len(pts)))
        point_check += int(np.abs(np.asarray(ins).sum(1) - g['n_pts']).sum())
        rec = {'gt': shares(ins, lab)}
        for r, dets in rows.items():
            b = dets[i]['boxes_lidar'][:, :7].astype(np.float32)
            ins = points_in_boxes_cpu(pts[:, :3], b) if len(b) else np.zeros((0, len(pts)))
            rec[r] = shares(ins, lab)
        per_frame[i] = rec
    out['points_in_gt_mismatch'] = point_check          # against the GT cache's own counts: must be 0

    def read(r, dets, cls):
        res = {'ap_all_sequences': P.score(gts, dets, True, 'rule_A', official, cls)} if not a.max_frames else {}
        g_use, d_use = [gts[i] for i in use], [dets[i] for i in use]
        res['ap'] = P.score(g_use, d_use, True, 'rule_A', official, cls)
        res['filter'] = {}
        for k in labellers:
            for what, col in (('class', 1), ('group', 2)):
                kept, removed, boxes = [], 0, 0
                for i, d in zip(use, d_use):
                    sh = per_frame[i][r][(cls, k)]
                    c = is_class(d['name'], cls)
                    keep = ~c | keep_after_filter(sh[0], sh[col])
                    removed += int((~keep).sum())
                    boxes += int(c.sum())
                    kept.append({**{q: d[q][keep] for q in ('boxes_lidar', 'name', 'score')}, 'frame_id': d['frame_id']})
                ap2 = P.score(g_use, kept, True, 'rule_A', official, cls)
                res['filter']['%s/%s' % (k, what)] = {
                    'ap': ap2, 'delta': [ap2[j] - res['ap'][j] for j in (0, 1)], 'removed': removed, 'boxes': boxes}
        counts = {b: 0 for b in BINS}
        recov, n_gt, nf_points = {k: 0 for k in labellers}, 0, []
        for i, g, d in zip(use, g_use, d_use):
            b = g['gt_boxes']
            if not len(b):
                continue
            m = is_class(g['gt_names'], cls) & (np.hypot(b[:, 0], b[:, 1]) <= P.RADIUS) & (g['n_pts'] >= 1)
            idx = np.flatnonzero(m & np.asarray(fov_mask(b, 60.0, 0.0), bool))
            if not len(idx):
                continue
            db = d['boxes_lidar'][is_class(d['name'], cls)][:, :7].astype(np.float32)
            iou = boxes_bev_iou_cpu(b[idx][:, :7].astype(np.float32), db).max(1) if len(db) else np.zeros(len(idx))
            for j, v in zip(idx, iou):
                name = miss_bin(float(v), CLASSES[cls][2])
                counts[name] += 1
                n_gt += 1
                if name == 'not_found':
                    nf_points.append(int(g['n_pts'][j]))
                    for k in labellers:
                        n, c, _ = (x[j] for x in per_frame[i]['gt'][(cls, k)])
                        recov[k] += int(n >= MIN_POINTS and c >= SHARE * n)
        res['misses'] = {'gt': n_gt, 'bins': counts, 'recoverable': recov,
                         'recoverable_share_of_gt': {k: v / max(n_gt, 1) for k, v in recov.items()},
                         'not_found_points_median': float(np.median(nf_points)) if nf_points else None}
        return res

    out['rows'] = {r: {c: read(r, dets, c) for c in CLASSES} for r, dets in rows.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
