"""Item 131 (i): count same-class overlapping pairs in a KITTI result.pkl (experiments_md T05 item 131).

Per-class NMS at threshold t leaves no two boxes of one class with BEV IoU above t; class-agnostic NMS also removes
boxes of other classes. This reads predictions only (no labels).

    python3 analysis/item131_nms_check.py --result A/result.pkl [--result B/result.pkl] [--thr 0.01]
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _init_path  # noqa: F401,E402  (pcdet from this checkout, before any pcdet import)


def same_class_pairs(boxes, names, iou_fn, thr):
    """{class: number of pairs of that class with BEV IoU > thr} for one frame; boxes (N, 7) in the LiDAR frame."""
    out = {}
    for name in sorted(set(names)):
        b = boxes[np.asarray(names) == name]
        if len(b) < 2:
            out[name] = 0
            continue
        iou = np.asarray(iou_fn(b, b), dtype=np.float64)
        out[name] = int(np.triu(iou > thr, k=1).sum())
    return out


def summarize(frames, iou_fn, thr):
    """frames: [(boxes, names)]. Returns (frames, predictions per frame, {class: pairs per frame}, {class: frames with a pair})."""
    tot, hit, n_pred = {}, {}, 0
    for boxes, names in frames:
        n_pred += len(names)
        for k, v in same_class_pairs(boxes, names, iou_fn, thr).items():
            tot[k] = tot.get(k, 0) + v
            hit[k] = hit.get(k, 0) + int(v > 0)
    n = max(len(frames), 1)
    return len(frames), n_pred / n, {k: v / n for k, v in tot.items()}, hit


def _bev_iou_cpu():
    import torch
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    def f(a, b):
        return iou3d_nms_utils.boxes_bev_iou_cpu(torch.from_numpy(np.ascontiguousarray(a[:, :7], dtype=np.float32)),
                                                 torch.from_numpy(np.ascontiguousarray(b[:, :7], dtype=np.float32))).numpy()
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--result', action='append', required=True)
    ap.add_argument('--thr', type=float, default=0.01)
    a = ap.parse_args(argv)
    iou_fn = _bev_iou_cpu()
    for path in a.result:
        with open(path, 'rb') as f:
            dets = pickle.load(f)
        frames = [(np.asarray(d['boxes_lidar']).reshape(-1, 7), list(d['name'])) for d in dets]
        n, per_frame, pairs, hit = summarize(frames, iou_fn, a.thr)
        print('%s: frames %d, predictions per frame %.2f, same-class pairs with BEV IoU > %.2f per frame %s, frames with '
              'such a pair %s' % (path, n, per_frame, a.thr, {k: round(v, 4) for k, v in pairs.items()}, hit))


if __name__ == '__main__':
    main()
