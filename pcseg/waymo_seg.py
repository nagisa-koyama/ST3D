"""Waymo reader and dataset for the next paper's pairs (N->W, W->N, W->P_f, P_s->W; experiments_md
memory/repo/pair_roles.md, episodes/20261231_02 §4.13).

- points: the detection paper's clouds, waymo_processed_data/<segment>/<frame>.npy, read as ST3D's WaymoDataset.get_lidar
  does: x, y, z in the vehicle frame (x forward, y left, z up, so PandaSet's axes; the origin is on the ground, not at the
  sensor), points in a no-label zone removed, tanh(intensity). First returns only.
- LIDARS: 'all' (the five LiDARs, the cloud of every detection row) or 'top'. Only the TOP LiDAR has point labels, so with
  'all' the points of the other four are input with the label IGNORE, about 10 % of a cloud and all within 25 m.
- labels: the files of tools/analysis/pcseg_waymo_labels.py, one label per TOP point of the stored cloud, in its order.
- frames: the labelled ones, about every fifth, from the index of the same script.
- FRONT_CONE (optional; the source of W->P_f, whose target covers the front 60 degrees): {FOV_DEG, HEADING_DEG}, the
  evaluation's cone (engine.cone_mask) about the TOP LiDAR's own x, y. Points and labels are cut by the same mask, in training
  and in evaluation.
"""
import json
import os

import numpy as np
import torch

from . import IGNORE
from .class_map import build_class_map
from .engine import cone_mask
from .pandaset_seg import PandasetSeg

TOP_XYZ = (1.43, 0.0, 2.184)      # the TOP extrinsic's translation, the same in all 1,000 segments (test_pcseg_waymo.py)
INDEX_VERSION = 1


def frame_key(segment, frame):
    """'waymo/<context name>/<frame>': a segment directory's fixed prefix and suffix carry nothing."""
    name = segment[len('segment-'):] if segment.startswith('segment-') else segment
    return 'waymo/%s/%04d' % (name.replace('_with_camera_labels', ''), frame)


def _label_file(label_root, segment, frame):
    return os.path.join(label_root, segment, '%04d.npz' % frame)


def read_points(root, label_root, segment, frame, lidars):
    """([N, 4] float32 x, y, z, tanh(intensity); [N] int64 row of each point in the stored cloud). Label-free: of the label
    file only the two point counts are read."""
    cloud = np.load(os.path.join(root, segment, '%04d.npy' % frame))
    with np.load(_label_file(label_root, segment, frame)) as z:
        n_top, n_file = (int(v) for v in z['n'])
    if len(cloud) != n_file:
        raise ValueError('%s/%04d: %d points, the labels were made for a cloud of %d' % (segment, frame, len(cloud), n_file))
    if lidars == 'top':
        cloud = cloud[:n_top]
    elif lidars != 'all':
        raise ValueError('LIDARS %r: top or all' % (lidars,))
    keep = np.flatnonzero(cloud[:, 5] == -1)                                   # get_lidar's no-label-zone filter
    points = cloud[keep, :4]
    points[:, 3] = np.tanh(points[:, 3])
    return points, keep


def read_labels(label_root, segment, frame):
    """[n_top] int64 Segmentation.Type of the first points of the stored cloud."""
    with np.load(_label_file(label_root, segment, frame)) as z:
        sem, n_top = z['sem'], int(z['n'][0])
    if len(sem) != n_top:
        raise ValueError('%s/%04d: %d labels for %d TOP points' % (segment, frame, len(sem), n_top))
    return sem.astype(np.int64)


def load_index(path, split):
    with open(path) as f:
        d = json.load(f)
    if d.get('version') != INDEX_VERSION:
        raise ValueError('%s: index version %s, not %d' % (path, d.get('version'), INDEX_VERSION))
    return d['splits'][split]


class WaymoSeg(torch.utils.data.Dataset):
    """cfg keys: ROOT (waymo_processed_data), LABEL_ROOT, INDEX, SPLIT ('train' / 'val'), LIDARS, SHIFT_COOR, CLASS_MAP,
    GRID_SIZE, AUG (training only; None = no augmentation), FRONT_CONE (optional), FRAME_STEP (optional: every k-th labelled
    frame of a segment) and SEGMENTS (optional: only these, for smokes; names absent from the split go to `skipped`)."""

    def __init__(self, cfg, training, logger=None):
        self.cfg, self.training = cfg, training
        self.root, self.label_root = cfg['ROOT'], cfg['LABEL_ROOT']
        self.lidars = cfg['LIDARS']
        if self.lidars not in ('top', 'all'):
            raise ValueError('LIDARS %r: top or all' % (self.lidars,))
        self.unlabelled_points = self.lidars == 'all'                          # some points of every frame have no label
        self.shift = np.asarray(cfg.get('SHIFT_COOR', [0.0, 0.0, 0.0]), dtype=np.float32)
        self.class_map = build_class_map(cfg['CLASS_MAP'])
        self.grid_size = float(cfg['GRID_SIZE'])
        self.aug = cfg.get('AUG', None) if training else None
        if cfg.get('FACTOR_OPS', None):
            raise NotImplementedError('WaymoSeg has no factor operators')
        self.factor_ops = None                                                 # what the joint reader asks for
        cone = cfg.get('FRONT_CONE', None)
        self.cone = None if cone is None else (float(cone['FOV_DEG']), float(cone.get('HEADING_DEG', 0.0)))
        step = int(cfg.get('FRAME_STEP', 1) or 1)
        if step < 1:
            raise ValueError('FRAME_STEP %d' % step)
        index = load_index(cfg['INDEX'], cfg['SPLIT'])
        wanted = cfg.get('SEGMENTS', None)
        self.skipped = [s for s in (wanted or []) if s not in index]
        self.sequences = [s for s in sorted(index) if not wanted or s in set(wanted)]
        self.frames = [(s, f) for s in self.sequences for f in index[s][::step]]
        if logger is not None:
            logger.info('WaymoSeg (%s, split %s): %d segments, %d labelled frames (every %d), LiDARs %s, front cone %s, shift %s'
                        % ('train' if training else 'eval', cfg['SPLIT'], len(self.sequences), len(self.frames), step,
                           self.lidars, self.cone, self.shift.tolist()))

    def __len__(self):
        return len(self.frames)

    def load(self, index):
        """Points (shifted) and model-class labels of one frame, before augmentation and voxelization."""
        segment, frame = self.frames[index]
        points, rows = read_points(self.root, self.label_root, segment, frame, self.lidars)
        top = self.class_map(read_labels(self.label_root, segment, frame))
        label = np.full(len(points), IGNORE, dtype=np.int64)
        has = rows < len(top)                                                  # the TOP LiDAR's points come first
        label[has] = top[rows[has]]
        if self.cone is not None:
            keep = cone_mask(points[:, :2] - np.asarray(TOP_XYZ[:2], dtype=np.float32), *self.cone)
            points, label = points[keep], label[keep]
        return points[:, :3] + self.shift, points[:, 3:4], label, frame_key(segment, frame)

    # Augmentation, voxelization and the sample format are PandasetSeg's, as for NuScenesSeg.
    __getitem__ = PandasetSeg.__getitem__
