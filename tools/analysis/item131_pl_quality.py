"""Item 131 D1 (experiments_md 20261003_05 §5 item 131, design fixed 2026-12-15 before any number): ANALYSIS.

Pseudo-label quality per pass of the ST3D++ rows on nuScenes -> KITTI, against KITTI TRAIN labels inside the camera field
of view. KITTI labels are read to explain a number, never to choose a setting.

Per row and pass (ps_label_e<k>.pkl in the row's W&B run directories):
  - Car positives per frame (label 1), ignored Car boxes per frame (label -1);
  - precision and recall at BEV IoU 0.5 and 0.7 against KITTI Car, one-to-one, positives taken by score;
  - positives that are not true positives at 0.7, split into 'on a labelled object' (BEV IoU >= 0.1 with any KITTI box
    of any class) and 'background' (no such box; this includes cars KITTI did not label);
  - Car positive pairs at BEV IoU > 0.1 per frame;
  - Pedestrian positives per frame, precision and recall at BEV IoU 0.5.
Only boxes whose centre projects into image 2 count (pseudo-label z minus the row's SHIFT_COOR z first).

Run from tools/ inside the container:
    python analysis/item131_pl_quality.py --out /home/koyama/data/item131/pl_quality.tsv \
        --row S51_666=z0eiz7ow ...
"""
import argparse
import glob
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _init_path  # noqa: F401,E402  (the live pcdet, never the image's copy)

KITTI_INFOS = '/home/koyama/data/kitti/kitti_infos_train.pkl'
NEAR_IOU = 0.1


def in_fov(xyz, calib, image_shape):
    """Boolean mask: points (N, 3) in the KITTI LiDAR frame that project into the image (depth > 0, inside H x W)."""
    if len(xyz) == 0:
        return np.zeros(0, dtype=bool)
    hom = np.concatenate([xyz, np.ones((len(xyz), 1))], axis=1)
    cam = calib['R0_rect'] @ calib['Tr_velo_to_cam'] @ hom.T          # (4, N)
    img = calib['P2'] @ cam                                            # (3 or 4, N)
    depth = img[2]
    ok = depth > 1e-6
    u = np.where(ok, img[0] / np.where(ok, depth, 1), -1)
    v = np.where(ok, img[1] / np.where(ok, depth, 1), -1)
    h, w = image_shape[:2]
    return ok & (u >= 0) & (u < w) & (v >= 0) & (v < h)


def match_one_to_one(iou, scores, thr):
    """Greedy one-to-one matching, predictions by descending score. iou is (P, G). Returns (tp mask over P, matched G)."""
    p, g = iou.shape
    tp = np.zeros(p, dtype=bool)
    used = np.zeros(g, dtype=bool)
    if p == 0 or g == 0:
        return tp, used
    for i in np.argsort(-scores, kind='stable'):
        cand = np.where(~used & (iou[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            tp[i] = True
            used[j] = True
    return tp, used


def frame_stats(ps, gt_boxes, gt_names, cls_label, cls_name, iou_fn, thrs):
    """Counts for one frame and one class. ps: (P, 9) pseudo-label boxes already in the FOV, any label.
    gt_boxes / gt_names: KITTI labels in the FOV (DontCare removed). Returns a dict of counts."""
    pos = ps[ps[:, 7] == cls_label]
    out = {'pos': len(pos), 'ign': int(np.sum(ps[:, 7] == -cls_label))}
    gt_c = gt_boxes[gt_names == cls_name]
    out['gt'] = len(gt_c)
    iou_c = iou_fn(pos[:, :7], gt_c) if len(pos) and len(gt_c) else np.zeros((len(pos), len(gt_c)))
    for t in thrs:
        tp, used = match_one_to_one(iou_c, pos[:, 8] if len(pos) else np.zeros(0), t)
        out['tp@%g' % t] = int(tp.sum())
        out['rec@%g' % t] = int(used.sum())
        if t == max(thrs):
            not_tp = ~tp
            iou_all = iou_fn(pos[:, :7], gt_boxes) if len(pos) and len(gt_boxes) else np.zeros((len(pos), len(gt_boxes)))
            near = (iou_all >= NEAR_IOU).any(axis=1) if iou_all.shape[1] else np.zeros(len(pos), dtype=bool)
            out['near'] = int(np.sum(not_tp & near))
            out['bg'] = int(np.sum(not_tp & ~near))
    if len(pos) > 1:
        pp = iou_fn(pos[:, :7], pos[:, :7])
        out['dup_pairs'] = int(np.sum(np.triu(pp > NEAR_IOU, k=1)))
    else:
        out['dup_pairs'] = 0
    return out


def pass_files(run_ids, base='/home/koyama/data/wandb'):
    """{pass: path}, later run directories overriding earlier ones (a resume continues the same row)."""
    files = {}
    for rid in run_ids:
        for d in glob.glob('%s/run-*-%s/files/ps_label' % (base, rid)):
            for f in glob.glob(d + '/ps_label_e*.pkl'):
                files[int(re.search(r'_e(\d+)\.pkl$', f).group(1))] = f
    return dict(sorted(files.items()))


def bev_iou_fn():
    import torch
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    def f(a, b):
        return iou3d_nms_utils.boxes_bev_iou_cpu(torch.from_numpy(np.ascontiguousarray(a[:, :7], dtype=np.float32)),
                                                 torch.from_numpy(np.ascontiguousarray(b[:, :7], dtype=np.float32))).numpy()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', action='append', required=True, help='NAME=runid[,runid...] (later ids override passes)')
    ap.add_argument('--shift_z', type=float, default=1.7, help="the row's DATA_CONFIG_TAR.SHIFT_COOR z")
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    infos = {i['point_cloud']['lidar_idx']: i for i in pickle.load(open(KITTI_INFOS, 'rb'))}
    iou_fn = bev_iou_fn()
    gt = {}
    for fid, info in infos.items():
        a = info['annos']
        names = a['name'][a['name'] != 'DontCare']
        boxes = a['gt_boxes_lidar'][:len(names)]
        m = in_fov(boxes[:, :3], info['calib'], info['image']['image_shape'])
        gt[fid] = (boxes[m], names[m])

    cols = ['row', 'pass', 'frames', 'car_pos', 'car_ign', 'car_gt', 'car_prec@0.5', 'car_prec@0.7', 'car_rec@0.5',
            'car_rec@0.7', 'car_near@0.7', 'car_bg@0.7', 'car_dup_pairs', 'ped_pos', 'ped_gt', 'ped_prec@0.5', 'ped_rec@0.5']
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as fo:
        fo.write('\t'.join(cols) + '\n')
        for spec in args.row:
            name, ids = spec.split('=')
            for k, path in pass_files(ids.split(',')).items():
                ps_all = pickle.load(open(path, 'rb'))
                car, ped = {}, {}
                n = 0
                for fid, v in ps_all.items():
                    info = infos[str(fid)]
                    ps = np.asarray(v['gt_boxes'], dtype=np.float64).reshape(-1, 9).copy()
                    ps[:, 2] -= args.shift_z
                    ps = ps[in_fov(ps[:, :3], info['calib'], info['image']['image_shape'])]
                    gb, gn = gt[str(fid)]
                    for acc, lab, cname, thrs in ((car, 1, 'Car', (0.5, 0.7)), (ped, 2, 'Pedestrian', (0.5,))):
                        for kk, vv in frame_stats(ps, gb, gn, lab, cname, iou_fn, thrs).items():
                            acc[kk] = acc.get(kk, 0) + vv
                    n += 1
                r = [name, k, n, car['pos'] / n, car['ign'] / n, car['gt'] / n,
                     car['tp@0.5'] / max(car['pos'], 1), car['tp@0.7'] / max(car['pos'], 1),
                     car['rec@0.5'] / max(car['gt'], 1), car['rec@0.7'] / max(car['gt'], 1),
                     car['near'] / max(car['pos'], 1), car['bg'] / max(car['pos'], 1), car['dup_pairs'] / n,
                     ped['pos'] / n, ped['gt'] / n, ped['tp@0.5'] / max(ped['pos'], 1), ped['rec@0.5'] / max(ped['gt'], 1)]
                line = '\t'.join(x if isinstance(x, str) else ('%d' % x if isinstance(x, (int, np.integer)) else '%.4f' % x)
                                 for x in r)
                fo.write(line + '\n')
                fo.flush()
                print(line, flush=True)


if __name__ == '__main__':
    main()
