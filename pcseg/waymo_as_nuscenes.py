"""Waymo's TOP LiDAR as the input of a model trained on nuScenes (spunet-nuscenes.yaml), for the N -> W methods and their scores
(development pair; experiments_md episodes/20270101_09 §4). The feeding is that of figures/20270101_06/dump_features.py:

- axes: nuScenes' LIDAR_TOP, x right and y forward, so (x, y, z) -> (-y, x, z);
- height: z shifted so that both grounds have the same height (rule G, from TRAIN clouds and the published extrinsics);
- intensity: Waymo's distribution mapped onto nuScenes' per ring group, from TRAIN clouds without labels.

LABELS False (what every method trains on): the label file's classes are never opened.
"""
import numpy as np

from .waymo_seg import WaymoSeg, frame_key, points_of, read_stored

TABLE = '/home/koyama/data/pcseg/factor_stats/waymo_intensity_top_to_nuscenes_rings.npz'
SHIFT_Z = -1.815 + 0.021


def turn(coord):
    return np.stack([-coord[:, 1], coord[:, 0], coord[:, 2]], 1).astype(np.float32)


class WaymoAsNuScenes(WaymoSeg):
    """data: the DATA block of cfgs/pcseg/spunet-waymo-top.yaml. Labels, when asked for, are Waymo's raw 23 (scoring and analysis)."""

    def __init__(self, data, split, labels, segments=None, logger=None):
        if data['NAME'] != 'WaymoSeg' or data['LIDARS'] != 'top' or float(data['GRID_SIZE']) != 0.05:
            raise ValueError('not the data block of spunet-waymo-top.yaml')
        cfg = {k: data[k] for k in ('ROOT', 'LABEL_ROOT', 'INDEX', 'LIDARS', 'GRID_SIZE')}
        cfg.update(SPLIT=split, CLASS_MAP='waymo_raw23', SHIFT_COOR=[0.0, 0.0, SHIFT_Z], FACTOR_OPS={'INTENSITY': {'TABLE': TABLE}})
        if segments is not None:
            cfg['SEGMENTS'] = list(segments)
        super().__init__(cfg, False, logger)
        self.labels = bool(labels)

    def load(self, index, draw=None):
        """(coord, intensity, raw label or None, key)."""
        if self.labels:
            coord, strength, label, key = super().load(index, draw)
            return turn(coord), strength, label, key
        segment, frame = self.frames[index]
        points, _ = points_of(read_stored(self.root, self.label_root, segment, frame, self.lidars))
        coord, key = points[:, :3] + self.shift, frame_key(segment, frame)
        idx, intensity = self.factor_ops(coord, points[:, 3], key, draw, None)
        return turn(coord[idx]), intensity[:, None], None, key
