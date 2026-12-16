"""Item 132 smoke: the one-class targets on a START config's source, under the released augmentation (bug-prevention
rule 4). ANALYSIS smoke (experiments_md T05 §5 item 132).

On N training frames spread evenly over the config's source (frame i * len // N):
  - every box that reaches the head is a Car (label 1), and only the source's Car class (nuScenes 'car', Waymo
    'Vehicle') becomes a Car;
  - the head has one heatmap channel and one positive peak per Car box (two boxes may share a pixel);
  - the augmented / raw mean Car length lies in [RATIO_LO, RATIO_HI]: about 0.875 under ROS [0.75, 1.0] x world scaling
    (the N->K starts), about 1.0 under world scaling alone (the Waymo start);
  - with LENGTH_RANGE given (the Waymo start's mask_boxes_outside_length), every head box's length lies inside it, and
    the raw Car boxes outside it are counted (the mask had something to remove);
  - the voxels hold at most 5 points and number at most 80,000;
  - with --upsample, every frame's source cloud gains points over the same frame without TRAIN_BEAM_UPSAMPLE (RBRS
    up-sampling ran; nuScenes only).
Prints one summary block; exits 1 if a check fails.

    python analysis/item132_targets_dump.py <cfg> <n_frames> <ratio_lo> <ratio_hi> [--length_range LO HI] [--upsample]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _init_path  # noqa: E402,F401


def raw_cars(ds, i):
    """Lengths of the raw source Car boxes with points."""
    import numpy as np
    info = ds.infos[i]
    if 'annos' in info:                                             # Waymo
        a = info['annos']
        keep = a['name'] == 'Vehicle'
        if 'num_points_in_gt' in a:
            keep &= a['num_points_in_gt'] >= 1
        return list(a['gt_boxes_lidar'][keep, 3])
    keep = info['gt_names'] == 'car'                                # nuScenes
    if 'num_lidar_pts' in info:
        keep &= info['num_lidar_pts'] >= 1
    return list(info['gt_boxes'][keep, 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('n', type=int)
    ap.add_argument('ratio_lo', type=float)
    ap.add_argument('ratio_hi', type=float)
    ap.add_argument('--length_range', type=float, nargs=2, default=None)
    ap.add_argument('--upsample', action='store_true')
    a = ap.parse_args()

    import numpy as np
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils
    cfg_from_yaml_file(a.cfg, cfg)
    logger = common_utils.create_logger()
    ds, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size=8, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    head = model.dense_head
    fmap = [int(s) // cfg.MODEL.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE for s in ds.grid_size[:2]][::-1]
    max_vox = cfg.DATA_CONFIG.DATA_PROCESSOR[-1].MAX_NUMBER_OF_VOXELS['train']

    fails, frames = [], []
    raw_len, aug_len = [], []
    n_total = len(ds.infos)
    idx = [i * n_total // a.n for i in range(a.n)]
    more_points = 0
    up_ratio = []
    for i in idx:
        d = ds[i]
        frames.append(d)
        raw_len += raw_cars(ds, i)
        aug_len += list(d['gt_boxes'][:, 3])
        if d['voxels'].shape[1] != 5 or d['voxels'].shape[0] > max_vox or max_vox != 80000:
            fails.append('frame %d: voxels %s (limit %d)' % (i, d['voxels'].shape, max_vox))
        if a.upsample:
            # the same keyframe with and without TRAIN_BEAM_UPSAMPLE (training mode, ego returns removed in both)
            up_pts = ds.get_lidar_with_sweeps(i, max_sweeps=1)
            saved = ds.dataset_cfg.pop('TRAIN_BEAM_UPSAMPLE')
            try:
                base_pts = ds.get_lidar_with_sweeps(i, max_sweeps=1)
            finally:
                ds.dataset_cfg['TRAIN_BEAM_UPSAMPLE'] = saved
            more_points += int(len(up_pts) > len(base_pts))
            up_ratio.append(len(up_pts) / max(1, len(base_pts)))
    labels = np.concatenate([f['gt_boxes'][:, 7] for f in frames])
    n_car = int((labels == 1).sum())
    if not np.all(labels == 1):
        fails.append('labels other than Car: %s' % np.unique(labels))

    peaks = boxes = 0
    hm_channels = set()
    for s in range(0, len(frames), 8):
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
    if not a.ratio_lo <= ratio <= a.ratio_hi:
        fails.append('augmented / raw mean Car length %.3f outside [%.3f, %.3f]' % (ratio, a.ratio_lo, a.ratio_hi))
    line_len = ''
    if a.length_range:
        lo, hi = a.length_range
        al = np.asarray(aug_len)
        out_head = int(((al < lo) | (al > hi)).sum())
        rl = np.asarray(raw_len)
        out_raw = int(((rl < lo) | (rl > hi)).sum())
        line_len = 'length range [%.1f, %.1f]: head boxes outside %d; raw Car boxes outside %d of %d (min %.2f, max %.2f)' \
            % (lo, hi, out_head, out_raw, rl.size, rl.min(), rl.max())
        if out_head:
            fails.append('%d head boxes outside the length range' % out_head)
    if a.upsample and more_points < len(frames):
        fails.append('%d of %d frames gained no points: RBRS up-sampling did not run' % (len(frames) - more_points, len(frames)))

    print('frames %d (every %d-th of %d), Car boxes in the head %d (raw source Car boxes with points %d), labels %s' % (
        len(frames), max(1, n_total // a.n), n_total, n_car, len(raw_len), sorted(set(labels.tolist()))))
    print('heatmap channels %s, positive peaks %d for %d Car boxes' % (sorted(hm_channels), peaks, boxes))
    print('mean Car length raw %.3f m, augmented %.3f m, ratio %.3f' % (np.mean(raw_len), np.mean(aug_len), ratio))
    print('voxels per frame max %d (limit %d), points per voxel %d' % (
        max(f['voxels'].shape[0] for f in frames), max_vox, frames[0]['voxels'].shape[1]))
    if line_len:
        print(line_len)
    if a.upsample:
        print('RBRS up-sampling: %d of %d frames gained points, points up / base mean %.3f (min %.3f, max %.3f)' % (
            more_points, len(frames), np.mean(up_ratio), np.min(up_ratio), np.max(up_ratio)))
    print('CHECKS ' + ('PASS' if not fails else 'FAIL: ' + '; '.join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
