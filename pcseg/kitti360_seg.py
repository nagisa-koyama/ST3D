"""KITTI-360 reader and dataset, the source of the pair K360->N (experiments_md memory/repo/pair_roles.md).

NOT RUN ON THE REAL DATA YET (2026-12-31: the data set needs a registration and is not on disk). Written from the
documentation page and the official kitti360Scripts; tests/test_pcseg_kitti360.py uses a synthetic drive.

- points: data_3d_raw/<drive>/velodyne_points/data/<frame, 10 digits>.bin, 4 float32: x forward, y left, z up in the
  sensor frame, and the reflectance in [0, 1]. The raw scans are NOT compensated for the car's motion during a rotation, unlike
  nuScenes', SemanticKITTI's and Waymo TOP's. DESKEW: True applies the official accumulation's correction (`deskew`).
- labels: KITTI-360 labels accumulated clouds, not scans. tools/analysis/pcseg_kitti360_labels.py gives every point of a scan
  the label of the nearest annotated point and stores the distance; the reader keeps labels up to MAX_LABEL_DIST metres, and
  a point farther than that is input with the label IGNORE.
- frames: the scans of the annotated windows, split by the official train / val window lists, from the same script's index.
"""
import json
import os

import numpy as np
import torch

from . import IGNORE
from .class_map import build_class_map
from .pandaset_seg import PandasetSeg

INDEX_VERSION = 1
NO_NEIGHBOUR = 65535              # stored distance (mm) of a point with no annotated point inside the search radius


def frame_key(drive, frame):
    """'k360/<drive number>/<frame>'."""
    return 'k360/%s/%010d' % (drive.replace('2013_05_28_drive_', '').replace('_sync', ''), frame)


def scan_file(root, drive, frame):
    return os.path.join(root, 'data_3d_raw', drive, 'velodyne_points', 'data', '%010d.bin' % frame)


def read_points(root, drive, frame):
    """[N, 4] float32 x, y, z, reflectance of one scan as stored."""
    pts = np.fromfile(scan_file(root, drive, frame), dtype=np.float32)
    if pts.size % 4:
        raise ValueError('%s/%010d: %d floats, not a multiple of 4' % (drive, frame, pts.size))
    return pts.reshape(-1, 4)


def deskew(xyz, rotvec, trans):
    """CurlVelodyneData of kitti360Scripts devkits/accumuLaser/src/utils.cpp: a point measured at the fraction
    s = atan2(y, x) / 2 pi of the rotation is moved by s times the motion (rotation vector, translation) of one scan. The
    published Python port (recoverKITTI360label, utils.py) computes s from y and z instead; the C++ code is followed."""
    xyz = np.asarray(xyz, dtype=np.float64)
    s = np.arctan2(xyz[:, 1], xyz[:, 0])[:, None] / (2 * np.pi)
    r = s * np.asarray(rotvec, dtype=np.float64)
    theta = np.linalg.norm(r, axis=1, keepdims=True)
    k = r / np.maximum(theta, 1e-300)
    c, si = np.cos(theta), np.sin(theta)
    turned = xyz * c + np.cross(k, xyz) * si + k * (k * xyz).sum(1, keepdims=True) * (1 - c)
    return np.where(theta > 1e-10, turned, xyz) + s * np.asarray(trans, dtype=np.float64)


def read_labels(label_root, drive, frame):
    """(sem [N] int64 KITTI-360 ids, dist [N] int64 mm to the annotated point, motion [6]: rotation vector, translation)."""
    with np.load(os.path.join(label_root, drive, '%010d.npz' % frame)) as z:
        return z['sem'].astype(np.int64), z['dist'].astype(np.int64), z['motion'].astype(np.float64)


def load_index(path, split):
    with open(path) as f:
        d = json.load(f)
    if d.get('version') != INDEX_VERSION:
        raise ValueError('%s: index version %s, not %d' % (path, d.get('version'), INDEX_VERSION))
    return d['splits'][split]


class Kitti360Seg(torch.utils.data.Dataset):
    """cfg keys: ROOT (the KITTI-360 directory), LABEL_ROOT, INDEX, SPLIT ('train' / 'val'), MAX_LABEL_DIST (m), SHIFT_COOR,
    CLASS_MAP, GRID_SIZE, AUG (training only), DESKEW (optional), FRAME_STEP (optional) and DRIVES (optional: only these)."""
    unlabelled_points = True

    def __init__(self, cfg, training, logger=None):
        self.cfg, self.training = cfg, training
        self.root, self.label_root = cfg['ROOT'], cfg['LABEL_ROOT']
        self.max_dist = float(cfg['MAX_LABEL_DIST'])
        if not 0 < self.max_dist < NO_NEIGHBOUR / 1000:
            raise ValueError('MAX_LABEL_DIST %s m' % self.max_dist)
        self.shift = np.asarray(cfg.get('SHIFT_COOR', [0.0, 0.0, 0.0]), dtype=np.float32)
        self.class_map = build_class_map(cfg['CLASS_MAP'])
        self.grid_size = float(cfg['GRID_SIZE'])
        self.aug = cfg.get('AUG', None) if training else None
        self.deskew = bool(cfg.get('DESKEW', False))
        for k in ('FACTOR_OPS', 'FRONT_CONE'):
            if cfg.get(k, None):
                raise NotImplementedError('Kitti360Seg has no %s' % k)
        self.factor_ops = None                                                 # what the joint reader asks for
        step = int(cfg.get('FRAME_STEP', 1) or 1)
        if step < 1:
            raise ValueError('FRAME_STEP %d' % step)
        index = load_index(cfg['INDEX'], cfg['SPLIT'])
        wanted = cfg.get('DRIVES', None)
        self.skipped = [s for s in (wanted or []) if s not in index]
        self.sequences = [s for s in sorted(index) if not wanted or s in set(wanted)]
        self.frames = [(s, f) for s in self.sequences for f in index[s][::step]]
        if logger is not None:
            logger.info('Kitti360Seg (%s, split %s): %d drives, %d scans (every %d), labels up to %.2f m, deskew %s, shift %s'
                        % ('train' if training else 'eval', cfg['SPLIT'], len(self.sequences), len(self.frames), step,
                           self.max_dist, self.deskew, self.shift.tolist()))

    def __len__(self):
        return len(self.frames)

    def load(self, index):
        """Points (shifted) and model-class labels of one scan, before augmentation and voxelization."""
        drive, frame = self.frames[index]
        points = read_points(self.root, drive, frame)
        sem, dist, motion = read_labels(self.label_root, drive, frame)
        if not len(points) == len(sem) == len(dist):
            raise ValueError('%s/%010d: %d points, %d labels, %d distances' % (drive, frame, len(points), len(sem), len(dist)))
        label = np.where(dist <= self.max_dist * 1000, self.class_map(sem), IGNORE)
        xyz = deskew(points[:, :3], motion[:3], motion[3:]).astype(np.float32) if self.deskew else points[:, :3]
        return xyz + self.shift, points[:, 3:4], label, frame_key(drive, frame)

    # Augmentation, voxelization and the sample format are PandasetSeg's, as for NuScenesSeg.
    __getitem__ = PandasetSeg.__getitem__
