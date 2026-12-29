"""Order check for experiments_md 20261003_05 §5 item 133 FRP (IV-D's pitch reliance of the cropped oracle): on strided KITTI val
frames, evaluation mode, the cropped O config and each pitch twin must hand prepare_data the SAME points (the camera-FOV crop
with the unrotated calibration comes first, in KittiDataset.__getitem__), and the twin's EVAL_OSENS2 must return exactly those
points rotated by osens2_utils.pitch_points. Run from ST3D/tools in the container:

    python analysis/item133_frp_order_check.py [--frames 20]

Exit 1 on any failure. ANALYSIS (no labels are read beyond what the loader keeps).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets import dataset as ds_mod  # noqa: E402
from pcdet.datasets import osens2_utils  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402
import make_item133_configs as m133  # noqa: E402

SEEN = {}


def capture():
    """Record the points entering prepare_data and the points EVAL_OSENS2 returns, per frame."""
    prep, arm = ds_mod.DatasetTemplate.prepare_data, osens2_utils.apply_in_prepare_data

    def prep_rec(self, data_dict):
        SEEN.setdefault('enter', []).append(np.array(data_dict['points'], copy=True))
        return prep(self, data_dict)

    def arm_rec(data_dict, cfg):
        out = arm(data_dict, cfg)
        SEEN.setdefault('arm_out', []).append(np.array(out['points'], copy=True))
        return out

    ds_mod.DatasetTemplate.prepare_data = prep_rec
    osens2_utils.apply_in_prepare_data = arm_rec


def dataset(path):
    cfg = cfg_from_yaml_file(path, EasyDict())
    d, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                               workers=0, logger=common_utils.create_logger(), training=False,
                               model_ontology=cfg.get('ONTOLOGY'))
    return d, cfg


def run(path, idx):
    SEEN.clear()
    d, cfg = dataset(path)
    enter, out = [], []
    for i in idx:
        SEEN.clear()
        d[i]
        enter.append(SEEN['enter'][0])
        out.append(SEEN.get('arm_out', [None])[0])
    return enter, out, cfg, [d.kitti_infos[i]['point_cloud']['lidar_idx'] for i in idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames', type=int, default=20)
    args = p.parse_args()
    capture()
    d0, _ = dataset(m133.f_cfg_path('O'))
    n = len(d0)
    idx = list(range(0, n, max(1, n // args.frames)))[:args.frames]
    base_enter, base_out, _, ids = run(m133.f_cfg_path('O'), idx)
    fails = 0
    assert all(o is None for o in base_out), 'the unperturbed config must not call EVAL_OSENS2'
    for p_ in m133.FRPITCH:
        enter, out, cfg, ids_p = run(m133.frpitch_twin_path(p_), idx)
        arm = cfg.DATA_CONFIG_TAR.EVAL_OSENS2
        same_in = same_rot = moved = 0
        for a, b, o in zip(base_enter, enter, out):
            same_in += a.shape == b.shape and np.array_equal(a, b)
            want = osens2_utils.pitch_points(b, arm.PITCH_DEG, arm.SENSOR_ORIGIN, arm.FORWARD_AXIS)
            same_rot += o is not None and np.array_equal(o, want)
            moved += o is not None and not np.array_equal(o[:, :3], b[:, :3])
        ok = ids_p == ids and same_in == len(idx) and same_rot == len(idx) and moved == len(idx)
        fails += not ok
        print('pitch %s (%+.1f deg): frames %d, same points into prepare_data as cropped O %d, EVAL_OSENS2 output = pitch_points '
              'of them %d, points moved %d, mean points per frame %.0f -> %s'
              % (p_, arm.PITCH_DEG, len(idx), same_in, same_rot, moved, np.mean([len(b) for b in enter]),
                 'passes' if ok else 'FAILS'))
    print('order check: %s' % ('passes' if fails == 0 else 'FAILS (%d)' % fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
