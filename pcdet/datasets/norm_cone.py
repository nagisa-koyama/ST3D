"""The per-frame cone of a limited-field-of-view sensor, for the normalization layers' statistics (`NORM_STATS_CONE: True` in a
dataset config; absent = unchanged).

Why (experiments_md 20261003_05 §5 item 74b; user decision 2026-11-29 ~11:10 JST 「flashはコーンの中だけを使う」, fixed before any
number): item 68's per-frame GroupNorm (and its IN / frame-LN variants) takes a BEV map's statistics over every cell. PandarGT
(flash) fills a 60 deg cone, so about 86 % of a flash frame's cells are empty by construction (item 45). With this key the
dataset emits `norm_cone` = [fov, heading, x0, y0, z0, x1, y1, z1] per frame, and a model built with
`MODEL.NORM_SWAP.CONE_STATS` takes each such frame's dense statistics over the cells of that cone
(pcdet/models/model_utils/norm_swap.py).

The cone is the scoring cone: `EVAL_FOV_DEGREE` (full angle) about `EVAL_FOV_HEADING` (degrees, the axis at that
counter-clockwise angle from +x), apex at the origin, forward half, as `DatasetTemplate.extract_fov_gt` and
`pcdet/utils/adabn_masked.bev_cone_mask` test it. In training the augmentor flips and rotates the frame, so the axis is tracked
through it with one probe point appended before the augmentor queue and removed right after it, before any processor sees the
points. Only augmentations whose effect on the axis the probe follows (or that leave it alone) are allowed; a world translation,
which would move the apex, is refused. UDA-legal: the cone is the sensor's field of view, no label is read.
Tests: tests/test_norm_swap_cone.py.
"""
import math

import numpy as np

PROBE_Z = 1.0e4      # no real point, box or augmentation reaches this height; scaling keeps it above PROBE_Z / 2
PROBE_R = 10.0
# Augmentations that keep the probe a probe: global flip / rotation / scaling move it as they move the frame; the object-level
# ones and gt_sampling touch points inside boxes only, and no box reaches PROBE_Z.
TRACKED_AUGS = ('gt_sampling', 'random_world_flip', 'random_world_rotation', 'random_world_scaling',
                'random_object_scaling', 'random_object_rotation', 'normalize_object_size')


def active_augs(dataset_cfg):
    aug = dataset_cfg.get('DATA_AUGMENTOR', None)
    if aug is None:
        return []
    disabled = set(aug.get('DISABLE_AUG_LIST', None) or [])
    return [a['NAME'] for a in (aug.get('AUG_CONFIG_LIST', None) or []) if a['NAME'] not in disabled]


def cone_of(dataset_cfg):
    """(fov_degree, heading_degree) if the dataset config sets NORM_STATS_CONE, else None."""
    if not dataset_cfg.get('NORM_STATS_CONE', False):
        return None
    fov = dataset_cfg.get('EVAL_FOV_DEGREE', None)
    if fov is None:
        raise ValueError('NORM_STATS_CONE needs EVAL_FOV_DEGREE (the scoring cone) in the same dataset config')
    if not 0.0 < float(fov) < 180.0:
        raise ValueError('NORM_STATS_CONE: EVAL_FOV_DEGREE %r is not a forward cone' % (fov,))
    untracked = [n for n in active_augs(dataset_cfg) if n not in TRACKED_AUGS]
    if untracked:
        raise ValueError('NORM_STATS_CONE cannot track the cone through %s' % untracked)
    return float(fov), float(dataset_cfg.get('EVAL_FOV_HEADING', 0.0))


def add_probe(points, heading_degree):
    """`points` with one probe row on the cone axis (x, y) at height PROBE_Z; every other column 0."""
    row = np.zeros((1, points.shape[1]), dtype=points.dtype)
    h = math.radians(heading_degree)
    row[0, 0], row[0, 1], row[0, 2] = PROBE_R * math.cos(h), PROBE_R * math.sin(h), PROBE_Z
    return np.concatenate([points, row], axis=0)


def pop_probe(points):
    """(`points` without the probe, the axis heading in degrees after whatever moved the probe)."""
    m = points[:, 2] > PROBE_Z / 2
    if int(m.sum()) != 1:
        raise RuntimeError('cone probe: %d probe rows after the augmentor, expected 1' % int(m.sum()))
    p = points[m][0]
    if math.hypot(float(p[0]), float(p[1])) < 1e-6:
        raise RuntimeError('cone probe collapsed onto the axis of rotation')
    return points[~m], math.degrees(math.atan2(float(p[1]), float(p[0])))


def params(fov_degree, heading_degree, point_cloud_range):
    """The per-frame `norm_cone` entry: [fov, heading, x0, y0, z0, x1, y1, z1] (float32)."""
    r = [float(v) for v in point_cloud_range]
    assert len(r) == 6, r
    return np.array([float(fov_degree), float(heading_degree)] + r, dtype=np.float32)
