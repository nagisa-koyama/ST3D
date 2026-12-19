"""Item 133 FR pre-GPU check (experiments_md 20261003_05 §5 item 133 FR, design fixed 2026-12-19 14:20 JST; bug-prevention rules 4
and 8). Run from ST3D/tools in the container. On 40 strided KITTI TRAIN frames, training mode with augmentation off, the same
np.random seed per frame for both loaders:

  - point, box and label rows (R5, R6, R7, R11, OI, I): every point of the cropped row (all columns) is a row of its full-cloud
    config's points on the same frame, and every box (class column included, so R7's ignore labels too) is a box of the full
    config's. A box may only be missing when the crop empties it (counted).
  - R8 / R9 (REGION_THIN on the cropped cloud): every point is a point of F's cropped O on the same frame. R9 keeps cropped O's
    boxes; R8's boxes are cropped O's less those its in-box thinning emptied (prepare_data's zero-point filter), each checked
    to hold no point. Over the frames the thinned side keeps 0.5 +- 0.1 of cropped O's points; on the other side R9 keeps every point
    inside an enlarged Car / Pedestrian / Cyclist box exactly, and R8 keeps >= 0.95 of the points outside them (the loader also
    thins inside Van / Truck / Misc boxes, which the model's boxes do not list).
  - LN rows: points and boxes equal the F row of the same letter on every frame, and MODEL.NORM_SWAP is {TYPE: layer}.
  - The swap acts (rule 4): R5, R6, R7, R11 differ from F's cropped O, and I from the cropped OI, on at least one frame.

    python analysis/item133_fr_subset_check.py [--frames 40] [--rows R6,OI,...] [--out /home/koyama/data/item133/FR/fr_subset_check.json]
Exit 1 on any failure.
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, '.'); sys.path.insert(0, 'analysis')
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from item133_aug import augmentation_off  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402
import make_item133_configs as m133  # noqa: E402

logger = common_utils.create_logger()
_DS = {}


def cfg_of(path):
    return cfg_from_yaml_file(path, EasyDict())


def ds(path):
    if path not in _DS:
        cfg = cfg_of(path)
        d, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                   workers=0, logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
        augmentation_off(d)
        _DS[path] = d
    return _DS[path]


def item(path, i):
    np.random.seed(i)
    return ds(path)[i]


def rows(a):
    return set(map(tuple, np.round(np.asarray(a, dtype=np.float64), 5).tolist()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames', type=int, default=40)
    p.add_argument('--rows', default=','.join(m133.FR_ROWS))
    p.add_argument('--out', default='/home/koyama/data/item133/FR/fr_subset_check.json')
    a = p.parse_args()
    from pcdet.datasets.osens2_utils import enlarge_boxes, in_any_box
    o_path = m133.f_cfg_path('O')
    out, bad = {}, []
    for r in a.rows.split(','):
        fr = m133.fr_cfg_path(r)
        n = len(ds(fr))
        idx = list(range(0, n, n // a.frames))[:a.frames]
        rec = dict(frames=len(idx))
        if r in m133.FR_LN_DATA:
            ns = cfg_of(fr).MODEL.get('NORM_SWAP', None)
            if ns is None or dict(ns) != {'TYPE': 'layer'}:
                bad.append('%s: MODEL.NORM_SWAP is %s' % (r, ns))
            ref = m133.f_cfg_path(m133.FR_LN_DATA[r])
            for i in idx:
                x, y = item(fr, i), item(ref, i)
                if rows(x['points']) != rows(y['points']) or rows(x['gt_boxes']) != rows(y['gt_boxes']):
                    bad.append('%s frame %d: data differ from the F row %s' % (r, i, m133.FR_LN_DATA[r]))
            rec['reference'] = ref
        elif r in m133.FR_REGION:
            side = cfg_of(fr).DATA_CONFIG.TRAIN_FACTOR_SWAP.REGION_THIN.SIDE
            margin = float(cfg_of(fr).DATA_CONFIG.TRAIN_FACTOR_SWAP.BOX_MARGIN)
            fg_o = fg_x = bg_o = bg_x = emptied = 0
            for i in idx:
                x, y = item(fr, i), item(o_path, i)
                px, py = rows(x['points']), rows(y['points'])
                if not px <= py:
                    bad.append('%s frame %d: %d points not in cropped O' % (r, i, len(px - py)))
                bx, by = rows(x['gt_boxes']), rows(y['gt_boxes'])
                if not bx <= by:
                    bad.append('%s frame %d: %d boxes not in cropped O' % (r, i, len(bx - by)))
                gone = by - bx
                if gone and side == 'background':
                    bad.append('%s frame %d: %d boxes of cropped O lost' % (r, i, len(gone)))
                for g in gone:   # R8: only a box the in-box thinning emptied may go (prepare_data's zero-point filter)
                    left = in_any_box(np.asarray(x['points'])[:, :3], np.asarray([g[:7]], dtype=np.float32)).sum()
                    if left:
                        bad.append('%s frame %d: a box with %d points left is missing' % (r, i, left))
                emptied += len(gone)
                boxes = enlarge_boxes(np.asarray(y['gt_boxes'])[:, :7], margin)
                ins_y = in_any_box(np.asarray(y['points'])[:, :3], boxes)
                ins_x = in_any_box(np.asarray(x['points'])[:, :3], boxes)
                fg_o += int(ins_y.sum()); bg_o += int((~ins_y).sum())
                fg_x += int(ins_x.sum()); bg_x += int((~ins_x).sum())
                if side == 'background' and ins_x.sum() != ins_y.sum():
                    bad.append('%s frame %d: in-box points %d of cropped O %d' % (r, i, ins_x.sum(), ins_y.sum()))
            fg_k, bg_k = fg_x / max(1, fg_o), bg_x / max(1, bg_o)
            thinned, other = (fg_k, bg_k) if side == 'foreground' else (bg_k, fg_k)
            if not 0.4 <= thinned <= 0.6:
                bad.append('%s: the thinned side (%s) keeps %.3f' % (r, side, thinned))
            if side == 'foreground' and other < 0.95:
                bad.append('%s: the background keeps %.3f' % (r, other))
            rec.update(side=side, in_box_kept=fg_k, outside_kept=bg_k, in_box_points_o=fg_o, outside_points_o=bg_o,
                       boxes_emptied=emptied)
        else:
            full = m133.FR_BASE[r]
            # the swap must act: against the unswapped cropped row (F's O; OI for I) the points or boxes differ on frames
            plain_ref = {'I': m133.fr_cfg_path('OI')}.get(r, None if r == 'OI' else o_path)
            kept, boxes_x, boxes_full, missing, differ = [], 0, 0, 0, 0
            for i in idx:
                x, y = item(fr, i), item(full, i)
                if plain_ref is not None:
                    z = item(plain_ref, i)
                    differ += int(rows(x['points']) != rows(z['points']) or rows(x['gt_boxes']) != rows(z['gt_boxes']))
                px, py = rows(x['points']), rows(y['points'])
                if not px <= py:
                    bad.append('%s frame %d: %d cropped points not in the full cloud' % (r, i, len(px - py)))
                bx, by = rows(x['gt_boxes']), rows(y['gt_boxes'])
                if not bx <= by:
                    bad.append('%s frame %d: %d boxes not in the full config' % (r, i, len(bx - by)))
                kept.append(len(x['points']) / max(1, len(y['points'])))
                boxes_x += len(bx); boxes_full += len(by); missing += len(by - bx)
                if x['points'].shape[1] != y['points'].shape[1]:
                    bad.append('%s frame %d: %d point columns against %d' % (r, i, x['points'].shape[1], y['points'].shape[1]))
            if plain_ref is not None and differ == 0:
                bad.append('%s: no frame differs from the unswapped cropped row (the swap does not act)' % r)
            rec.update(frames_differing_from_unswapped=differ if plain_ref else None)
            rec.update(kept_mean=float(np.mean(kept)), kept_min=float(np.min(kept)), kept_max=float(np.max(kept)),
                       boxes_cropped=boxes_x, boxes_full=boxes_full, boxes_missing=missing,
                       point_columns=int(x['points'].shape[1]), reference=full)
        out[r] = rec
        print(r, rec, flush=True)
        _DS.clear()
    json.dump(dict(rows=out, failures=bad), open(a.out, 'w'), indent=1)
    print('failures', len(bad), bad[:10])
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
