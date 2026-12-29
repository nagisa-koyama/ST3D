"""nuScenes-lidarseg reader and dataset for the reproduction gate G0 (experiments_md episodes/20261116_01 §5), in
Pointcept's NuScenesDataset convention (pointcept/datasets/nuscenes.py, get_data):

- points: the keyframe LIDAR_TOP .pcd.bin of the detection tree, 5 float32 per point; x, y, z in the sensor frame,
  intensity / 255. Pointcept reads only `lidar_path`: no sweeps, no ego-point removal, no range clip. (pcdet's
  nuScenes loader removes ego points and is not used.)
- labels: lidarseg/<version>/<token>_lidarseg.bin of the separate lidarseg tree, one uint8 per point, mapped with
  the `nuscenes_lidarseg16` class map. A label count different from the point count raises.
- frames: the index written by tools/analysis/pcseg_nuscenes_index.py (sample.json order, the devkit's split).
- FACTOR_OPS (optional, absent by default; pair P2, episodes/20261128_01): an INTENSITY block of pcseg/factor_ops.py
  for sensor 'nuscenes'. It transforms the intensity only, keyed by the sample token; points and labels are unchanged.
- AXES (optional, absent by default; scoring a PandaSet model, episodes/20261227_02 §5.1): 'x_forward' turns the sensor
  frame (x right, y forward) into PandasetSeg's axes (x forward, y left). The training augmentation turns a cloud with
  probability 0.5 only, so a model has seen one heading more than the others.
"""
import json
import os

import numpy as np
import torch

from .class_map import build_class_map
from .pandaset_seg import PandasetSeg


SENSOR = 'nuscenes'          # the factor-ops sensor name (pcseg/factor_ops.py)
INTENSITY_STEP = 1 / 255.0    # stored integers 0..255, read as / 255


def read_points(root, lidar_rel):
    """The points of read_frame, label-free: [N, 4] float32 x, y, z, intensity / 255 (the lidarseg file is not read)."""
    pts = np.fromfile(os.path.join(root, lidar_rel), dtype=np.float32)
    if pts.size % 5:
        raise ValueError('%s: %d floats, not a multiple of 5' % (lidar_rel, pts.size))
    pts = pts.reshape(-1, 5)
    return np.concatenate([pts[:, :3], pts[:, 3:4] / 255], axis=1).astype(np.float32)


def read_frame(root, lidarseg_root, lidar_rel, label_rel):
    """Returns (points [N, 4] float32 x, y, z, intensity / 255 in the LIDAR_TOP frame, raw [N] int64 lidarseg index)."""
    pts = np.fromfile(os.path.join(root, lidar_rel), dtype=np.float32)
    if pts.size % 5:
        raise ValueError('%s: %d floats, not a multiple of 5' % (lidar_rel, pts.size))
    pts = pts.reshape(-1, 5)
    raw = np.fromfile(os.path.join(lidarseg_root, label_rel), dtype=np.uint8).astype(np.int64)
    if len(raw) != len(pts):
        raise ValueError('%s: %d points but %d labels (%s)' % (lidar_rel, len(pts), len(raw), label_rel))
    points = np.concatenate([pts[:, :3], pts[:, 3:4] / 255], axis=1).astype(np.float32)
    return points, raw


def turn_axes(xyz, axes):
    """LIDAR_TOP coordinates in the asked axes: None = as stored (x right, y forward); 'x_forward' = x forward, y left."""
    if axes is None:
        return xyz
    if axes != 'x_forward':
        raise ValueError('unknown AXES %r' % (axes,))
    return np.stack([xyz[:, 1], -xyz[:, 0], xyz[:, 2]], axis=1)


def load_index(path):
    with open(path) as f:
        return json.load(f)


class NuScenesSeg(torch.utils.data.Dataset):
    """cfg keys: ROOT (detection tree holding samples/), LIDARSEG_ROOT, INDEX (from pcseg_nuscenes_index.py), SPLIT
    ('train' / 'val'), SHIFT_COOR, CLASS_MAP, GRID_SIZE, AUG (training only; None = no augmentation), and SCENES
    (optional: keep only these scene names of the split, for smokes; names absent from the split go to `skipped`)."""

    def __init__(self, cfg, training, logger=None):
        self.cfg, self.training = cfg, training
        self.root, self.lidarseg_root = cfg['ROOT'], cfg['LIDARSEG_ROOT']
        self.shift = np.asarray(cfg.get('SHIFT_COOR', [0.0, 0.0, 0.0]), dtype=np.float32)
        self.class_map = build_class_map(cfg['CLASS_MAP'])
        self.grid_size = float(cfg['GRID_SIZE'])
        self.aug = cfg.get('AUG', None) if training else None
        self.axes = cfg.get('AXES', None)
        turn_axes(np.zeros((0, 3), dtype=np.float32), self.axes)                # raises on an unknown value
        ops = cfg.get('FACTOR_OPS', None)
        if ops and self.axes is not None:
            raise ValueError('AXES with FACTOR_OPS: the operators read the stored axes')
        if ops:
            from .factor_ops import FactorOps
            self.factor_ops = FactorOps(dict(ops), SENSOR, self.shift)
        else:
            self.factor_ops = None
        index = load_index(cfg['INDEX'])
        self.split = cfg['SPLIT']
        self.frames = index[self.split]
        self.skipped = []
        scenes = cfg.get('SCENES', None)
        if scenes:
            present = {r[3] for r in self.frames}
            self.skipped = [s for s in scenes if s not in present]
            self.frames = [r for r in self.frames if r[3] in set(scenes)]
        self.sequences = sorted({r[3] for r in self.frames})                  # scenes; train_seg checks the count
        if logger is not None:
            logger.info('NuScenesSeg (%s, split %s): %d scenes, %d frames, index %s'
                        % ('train' if training else 'eval', self.split, len(self.sequences), len(self.frames),
                           cfg['INDEX']))
            if self.axes is not None:
                logger.info('NuScenesSeg: axes %s, shift %s' % (self.axes, self.shift.tolist()))
            if self.factor_ops is not None:
                logger.info('NuScenesSeg (%s): factor ops, a fixed frame-keyed counterfactual set: %s'
                            % ('train' if training else 'eval', self.factor_ops.describe()))

    def __len__(self):
        return len(self.frames)

    def load(self, index):
        """Points (shifted) and model-class labels of one frame, before augmentation and voxelization."""
        token, lidar_rel, label_rel, _ = self.frames[index]
        points, raw = read_frame(self.root, self.lidarseg_root, lidar_rel, label_rel)
        coord = turn_axes(points[:, :3], self.axes) + self.shift
        if self.factor_ops is None:
            return coord, points[:, 3:4], self.class_map(raw), token
        idx, intensity = self.factor_ops(coord, points[:, 3], token)
        if len(idx) != len(coord):
            raise ValueError('%s: P2 factor ops must keep every point' % token)
        return coord, intensity[:, None], self.class_map(raw), token

    # Augmentation, voxelization and the sample format are PandasetSeg's (they only use load(), training, aug and
    # grid_size), so both datasets feed the same collate, loss and evaluate().
    __getitem__ = PandasetSeg.__getitem__
