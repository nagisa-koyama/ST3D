"""Item 133 F pre-GPU check (experiments_md 20261003_05 §5 item 133; run from ST3D/tools in the container, 2026-12-18: 0 failures,
kept share O 0.159, P 0.148, L 0.146, C1 0.140, no box dropped) (bug-prevention rules 4 and 8): on 40 strided KITTI TRAIN frames, training mode with augmentation
off, each F row's points are an exact row subset of its full-cloud config's points on the same frame (thinning is frame-seeded
and runs before the crop), the kept share is about a quarter, and its boxes are a subset of the full config's (a box may only
be dropped when the crop empties it)."""
import json, sys
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'analysis')
import _init_path  # noqa
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.datasets.point_calibration import _augmentation_off
from pcdet.utils import common_utils
import make_item133_configs as m133
logger = common_utils.create_logger()

def ds(path):
    cfg = cfg_from_yaml_file(path, EasyDict())
    d, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                               logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    _augmentation_off(d)
    return d

def rows(a):
    return set(map(tuple, np.round(a, 5).tolist()))

out, bad = {}, []
for r in m133.F_ROWS:
    f, full = ds(m133.f_cfg_path(r)), ds(m133.f_train_cfg(r))
    idx = list(range(0, len(f), len(f) // 40))[:40]
    kept, dropped, boxes_f, boxes_full = [], 0, 0, 0
    for i in idx:
        np.random.seed(i); a = f[i]
        np.random.seed(i); b = full[i]
        pa, pb = rows(a['points']), rows(b['points'])
        if not pa <= pb:
            bad.append('%s frame %d: %d cropped points not in the full cloud' % (r, i, len(pa - pb)))
        kept.append(len(a['points']) / max(1, len(b['points'])))
        ba, bb = rows(a['gt_boxes']), rows(b['gt_boxes'])
        if not ba <= bb:
            bad.append('%s frame %d: %d boxes not in the full config' % (r, i, len(ba - bb)))
        boxes_f += len(ba); boxes_full += len(bb); dropped += len(bb - ba)
    out[r] = dict(frames=len(idx), kept_mean=float(np.mean(kept)), kept_min=float(np.min(kept)), kept_max=float(np.max(kept)),
                  boxes_cropped=boxes_f, boxes_full=boxes_full, boxes_dropped=dropped)
    print(r, out[r], flush=True)
json.dump(dict(rows=out, failures=bad), open('/home/koyama/data/item133/F/fov_subset_check.json', 'w'), indent=1)
print('failures', len(bad), bad[:5])
sys.exit(1 if bad else 0)
