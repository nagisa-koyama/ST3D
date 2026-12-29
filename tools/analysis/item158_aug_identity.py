"""Item 158 (experiments_md 20261003_05 §5 item 158), bug-prevention rule 8: on real TRAINING frames, the boxes leave the
augmentor with their input sizes up to ONE factor per frame (world scaling) when random_object_scaling is disabled, while
the world augmentations still move them; on the reference config the per-box size ratios differ inside a frame (object
scaling acts). CPU, training mode, no target data.

    python3 analysis/item158_aug_identity.py <cfg> <DATA_CONFIG | DATA_CONFIGS block> <n_frames> <stride> <out.json>

The augmentor's queue is wrapped with two recorders (input and output gt_boxes, same order: every queued step acts on the
boxes in place and none drops one; the class filter runs after the queue). Per frame: size ratio out / in over every box
and dimension, its spread (max - min), and the largest centre displacement.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/, where _init_path lives
import _init_path  # noqa: F401,E402
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.utils import common_utils


def frame_stats(box_in, box_out):
    if len(box_in) == 0:
        return {'boxes': 0}
    assert box_in.shape == box_out.shape, (box_in.shape, box_out.shape)
    r = box_out[:, 3:6].astype(np.float64) / box_in[:, 3:6].astype(np.float64)
    return {'boxes': int(len(box_in)), 'ratio_min': float(r.min()), 'ratio_max': float(r.max()),
            'spread': float(r.max() - r.min()), 'moved': float(np.abs(box_out[:, :3] - box_in[:, :3]).max())}


def main(cfg_file, key, n, stride, out):
    cfg = EasyDict()
    cfg_from_yaml_file(cfg_file, cfg)
    dcs = cfg.get('DATA_CONFIGS') or {'DATA_CONFIG': cfg.DATA_CONFIG}
    ds, _, _ = build_dataloader(dataset_cfg=dcs[key], class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=common_utils.create_logger(), training=True, model_ontology=cfg.get('ONTOLOGY'))
    aug = ds.data_augmentor
    queue = [f.func.__name__ for f in aug.data_augmentor_queue]
    rec = {}

    def rec_in(data_dict=None):
        rec['in'] = np.array(data_dict['gt_boxes'], copy=True)
        return data_dict

    def rec_out(data_dict=None):
        rec['out'] = np.array(data_dict['gt_boxes'], copy=True)
        return data_dict

    aug.data_augmentor_queue = [rec_in] + list(aug.data_augmentor_queue) + [rec_out]
    np.random.seed(0)
    frames = []
    for i in range(0, n * stride, stride):
        rec.clear()
        ds[i]
        s = frame_stats(rec['in'], rec['out'])
        s['index'] = i
        frames.append(s)
    with_boxes = [f for f in frames if f['boxes'] > 0]
    multi = [f for f in frames if f['boxes'] >= 2]
    summary = {
        'cfg': cfg_file, 'block': key, 'queue': queue, 'frames': len(frames), 'frames_with_boxes': len(with_boxes),
        'max_spread': max((f['spread'] for f in with_boxes), default=None),
        'frames_spread_over_1e-3_of_multi_box': sum(f['spread'] > 1e-3 for f in multi), 'multi_box_frames': len(multi),
        'frames_moved': sum(f['moved'] > 1e-3 for f in with_boxes),
    }
    json.dump({'summary': summary, 'frames': frames}, open(out, 'w'), indent=1)
    print(json.dumps(summary))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
