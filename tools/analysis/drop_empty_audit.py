"""Audit of drop_empty_gt_boxes after the range mask (experiments_md 20261003_05 §5 item 151; bug-prevention rule 7).
CPU, ANALYSIS. Run from tools/ as a Slurm CPU job.

    python analysis/drop_empty_audit.py <out.json> <n frames> <cfg> [<cfg> ...]

drop_empty_gt_boxes drops every positive box holding no point when it runs. Listed after mask_points_and_boxes_outside_range
it therefore also drops the boxes the RANGE MASK leaves without a point (all their points outside the range, a corner
inside), which a row without the step trains on (the source-only rows and the loader-thinned lattice rows, whose
RING_PATTERN.RECOUNT_GT_POINTS goes through prepare_data's zero-point filter BEFORE the processor). Item 151 found this
on PandaSet (0.38 Car per frame). This script counts, per config's SOURCE training pipeline, the positive boxes without
a point at the range mask's exit, and among them those whose centre lies in the BEV grid (the ones CenterHead assigns a
target to, so the ones a control trains and the row does not). Point-dropping steps after the range mask
(sample_points_hist_based, sample_points, sample_points_by_voxels, drop_empty_gt_boxes) are replaced by the identity:
the count does not depend on them, and their calibration is not needed. Frames: n drawn without replacement with
RandomState(0); augmentation seeded 1000 + index.
"""
import json
import random
import sys

import numpy as np

DROPPING = ('sample_points_hist_based', 'sample_points', 'sample_points_by_voxels', 'drop_empty_gt_boxes',
            'sample_points_learned')


def pre_empty_counts(points_xyz, boxes, pcr, k, in_box):
    """Per class (1..k): positive boxes, positive boxes with no point, and of those the ones with centre in the grid."""
    out = np.zeros((3, k), dtype=np.int64)
    if boxes is None or not len(boxes):
        return out
    b = np.asarray(boxes)
    b = b[b[:, 7] > 0]
    if not len(b):
        return out
    cnt = in_box(points_xyz, b)
    ingrid = (b[:, 0] >= pcr[0]) & (b[:, 0] < pcr[3]) & (b[:, 1] >= pcr[1]) & (b[:, 1] < pcr[4])
    for c in range(k):
        m = b[:, 7].astype(int) == c + 1
        out[0, c] = int(m.sum())
        out[1, c] = int((m & (cnt == 0)).sum())
        out[2, c] = int((m & (cnt == 0) & ingrid).sum())
    return out


def data_configs(cfg):
    """(name, data config) per source, as train.py reads them: DATA_CONFIG, or each platform of DATA_CONFIGS."""
    if cfg.get('DATA_CONFIG', None):
        return [('DATA_CONFIG', cfg.DATA_CONFIG)]
    return list(cfg.DATA_CONFIGS.items())


def run(cfg_path, n, logger):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cfg = cfg_from_yaml_file(cfg_path, EasyDict())
    return [dict(run_one(cfg, name, dcfg, n, logger), cfg=cfg_path, block=name) for name, dcfg in data_configs(cfg)]


def run_one(cfg, name, dcfg, n, logger):
    import torch  # noqa: F401
    from pcdet.datasets import build_dataloader
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    ds, _, _ = build_dataloader(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                workers=0, logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    queue = ds.data_processor.data_processor_queue
    names = [getattr(getattr(f, 'func', None), '__name__', '') for f in queue]
    assert 'mask_points_and_boxes_outside_range' in names, names
    mi = names.index('mask_points_and_boxes_outside_range')
    pcr = np.asarray(ds.point_cloud_range, dtype=np.float64)
    k = len(cfg.CLASS_NAMES)
    cap = {}

    def in_box(pts, b):
        return roiaware_pool3d_utils.points_in_boxes_cpu(np.ascontiguousarray(pts, dtype=np.float32),
                                                         np.ascontiguousarray(b[:, :7], dtype=np.float32)).sum(1)

    def wrap(f, i, name):
        def g(data_dict):
            if i > mi and name in DROPPING:
                return data_dict
            out = f(data_dict=data_dict)
            if i == mi:
                cap['c'] = pre_empty_counts(out['points'][:, :3], out.get('gt_boxes'), pcr, k, in_box)
            return out
        return g
    ds.data_processor.data_processor_queue = [wrap(f, i, nm) for i, (f, nm) in enumerate(zip(queue, names))]

    frames = np.sort(np.random.RandomState(0).choice(len(ds), size=min(n, len(ds)), replace=False))
    tot = np.zeros((3, k), dtype=np.int64)
    for i in frames:
        np.random.seed(1000 + int(i)); random.seed(1000 + int(i))
        cap.pop('c', None)
        ds[int(i)]
        tot += cap['c']
    f = len(frames)
    per_class = {c: {'positives_per_frame': tot[0, j] / f, 'no_point': int(tot[1, j]), 'no_point_in_grid': int(tot[2, j]),
                     'no_point_in_grid_per_frame': tot[2, j] / f,
                     'share_of_positives': (tot[2, j] / tot[0, j]) if tot[0, j] else None}
                 for j, c in enumerate(cfg.CLASS_NAMES)}
    return {'frames': f, 'dataset_len': len(ds), 'steps': names,
            'point_cloud_range': pcr.tolist(), 'per_class': per_class}


def main():
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    out, n, cfgs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    res = []
    for c in cfgs:
        for r in run(c, n, logger):
            res.append(r)
            print(json.dumps({'cfg': c, 'block': r['block'], 'frames': r['frames'],
                              'Car': r['per_class'].get('Car')}, default=float), flush=True)
        json.dump(res, open(out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
