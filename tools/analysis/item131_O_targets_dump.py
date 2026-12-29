"""Item 131 (O) smoke: the one-class targets on the source, under the released augmentation (bug-prevention rule 4).

ANALYSIS smoke (experiments_md T05 item 131 (O)). On the first N training frames of the config's source:
  - every box that reaches the head is a Car (label 1), and only nuScenes 'car' boxes become Cars;
  - the head has one heatmap channel and one positive peak per Car box (two boxes may share a pixel);
  - ROS [0.75, 1.0] and world scaling [0.95, 1.05] shrink the Car boxes: the augmented / raw mean length should be
    near 0.875;
  - the voxels hold at most 5 points and number at most 80,000.
Prints one summary block; exits 1 if a check fails.

    python analysis/item131_O_targets_dump.py <cfg> <n_frames>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _init_path  # noqa: E402,F401


def main():
    cfg_file, n = sys.argv[1], int(sys.argv[2])
    import numpy as np
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils
    cfg_from_yaml_file(cfg_file, cfg)
    logger = common_utils.create_logger()
    ds, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size=8, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    head = model.dense_head
    fmap = [int(s) // cfg.MODEL.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE for s in ds.grid_size[:2]][::-1]

    fails, frames = [], []
    raw_len, aug_len = [], []
    for i in range(n):
        d = ds[i]
        frames.append(d)
        info = ds.infos[i]
        keep = info['gt_names'] == 'car'
        if 'num_lidar_pts' in info:
            keep &= info['num_lidar_pts'] >= 1
        raw_len += list(info['gt_boxes'][keep, 3])
        aug_len += list(d['gt_boxes'][:, 3])
        if d['voxels'].shape[1] != 5 or d['voxels'].shape[0] > 80000:
            fails.append('frame %d: voxels %s' % (i, d['voxels'].shape))
    labels = np.concatenate([f['gt_boxes'][:, 7] for f in frames])
    n_car = int((labels == 1).sum())
    if not np.all(labels == 1):
        fails.append('labels other than Car: %s' % np.unique(labels))

    peaks = boxes = 0
    hm_channels = set()
    for s in range(0, n, 8):
        batch = ds.collate_batch(frames[s:s + 8])
        gt = torch.from_numpy(batch['gt_boxes']).float()
        t = head.assign_targets(gt, feature_map_size=fmap)
        hm = t['heatmaps'][0]
        hm_channels.add(int(hm.shape[1]))
        peaks += int(hm.eq(1).sum())
        boxes += int((gt[..., 7] == 1).sum())
    if hm_channels != {1}:
        fails.append('heatmap channels %s' % hm_channels)
    if peaks > boxes or peaks < 0.97 * boxes:
        fails.append('peaks %d against Car boxes %d' % (peaks, boxes))
    ratio = float(np.mean(aug_len) / np.mean(raw_len)) if raw_len and aug_len else float('nan')
    if not 0.80 <= ratio <= 0.95:
        fails.append('augmented / raw mean Car length %.3f (ROS x world scaling should give about 0.875)' % ratio)

    print('frames %d, Car boxes in the head %d (raw nuScenes car boxes with points %d), labels %s' % (
        n, n_car, len(raw_len), sorted(set(labels.tolist()))))
    print('heatmap channels %s, positive peaks %d for %d Car boxes' % (sorted(hm_channels), peaks, boxes))
    print('mean Car length raw %.3f m, augmented %.3f m, ratio %.3f' % (np.mean(raw_len), np.mean(aug_len), ratio))
    print('voxels per frame max %d, points per voxel %d' % (max(f['voxels'].shape[0] for f in frames),
                                                           frames[0]['voxels'].shape[1]))
    print('CHECKS ' + ('PASS' if not fails else 'FAIL: ' + '; '.join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
