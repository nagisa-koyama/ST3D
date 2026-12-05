import torch
import numpy as np
import numba
import copy
from ...utils import common_utils
from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...ops.iou3d_nms import iou3d_nms_utils

import warnings
try:
    from numba.errors import NumbaPerformanceWarning
    warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
except:
    pass


def random_flip_along_x(gt_boxes, points):
    """
    Args:
        gt_boxes: (N, 7 + C), [x, y, z, dx, dy, dz, heading, [vx], [vy]]
        points: (M, 3 + C)
    Returns:
    """
    enable = np.random.choice([False, True], replace=False, p=[0.5, 0.5])
    if enable:
        gt_boxes[:, 1] = -gt_boxes[:, 1]
        gt_boxes[:, 6] = -gt_boxes[:, 6]
        points[:, 1] = -points[:, 1]

        if gt_boxes.shape[1] > 7:
            gt_boxes[:, 8] = -gt_boxes[:, 8]

    return gt_boxes, points


def random_flip_along_y(gt_boxes, points):
    """
    Args:
        gt_boxes: (N, 7 + C), [x, y, z, dx, dy, dz, heading, [vx], [vy]]
        points: (M, 3 + C)
    Returns:
    """
    enable = np.random.choice([False, True], replace=False, p=[0.5, 0.5])
    if enable:
        gt_boxes[:, 0] = -gt_boxes[:, 0]
        gt_boxes[:, 6] = -(gt_boxes[:, 6] + np.pi)
        points[:, 0] = -points[:, 0]

        if gt_boxes.shape[1] > 7:
            gt_boxes[:, 7] = -gt_boxes[:, 7]

    return gt_boxes, points


def global_rotation(gt_boxes, points, rot_range):
    """
    Args:
        gt_boxes: (N, 7 + C), [x, y, z, dx, dy, dz, heading, [vx], [vy]]
        points: (M, 3 + C),
        rot_range: [min, max]
    Returns:
    """
    noise_rotation = np.random.uniform(rot_range[0], rot_range[1])
    points = common_utils.rotate_points_along_z(points[np.newaxis, :, :], np.array([noise_rotation]))[0]
    gt_boxes[:, 0:3] = common_utils.rotate_points_along_z(gt_boxes[np.newaxis, :, 0:3], np.array([noise_rotation]))[0]
    gt_boxes[:, 6] += noise_rotation
    if gt_boxes.shape[1] > 7:
        gt_boxes[:, 7:9] = common_utils.rotate_points_along_z(
            np.hstack((gt_boxes[:, 7:9], np.zeros((gt_boxes.shape[0], 1))))[np.newaxis, :, :],
            np.array([noise_rotation])
        )[0][:, 0:2]

    return gt_boxes, points


def global_scaling(gt_boxes, points, scale_range):
    """
    Args:
        gt_boxes: (N, 7), [x, y, z, dx, dy, dz, heading]
        points: (M, 3 + C),
        scale_range: [min, max]
    Returns:
    """
    if scale_range[1] - scale_range[0] < 1e-3:
        return gt_boxes, points
    noise_scale = np.random.uniform(scale_range[0], scale_range[1])
    points[:, :3] *= noise_scale
    gt_boxes[:, :6] *= noise_scale
    return gt_boxes, points


def global_sampling(gt_boxes, points, gt_boxes_mask, sample_ratio_range, prob):
    """
    Args:
        gt_boxes: (N, 7), [x, y, z, dx, dy, dz, heading]
        points: (M, 3 + C)
        gt_boxes_mask: (N), boolen mask for gt_boxes
        sample_ratio_range: [min, max]. ratio to keep points remain.
        prob: prob to dentermine whether sampling this frame

    Returns:

    """
    if np.random.uniform(0, 1) > prob:
        return gt_boxes, points, gt_boxes_mask

    num_points = points.shape[0]
    sample_ratio = np.random.uniform(sample_ratio_range[0], sample_ratio_range[1])
    remain_points_num = int(num_points * sample_ratio)

    # shuffle points
    shuffle_idx = np.random.permutation(points.shape[0])
    points = points[shuffle_idx]

    # sample points
    points = points[:remain_points_num]

    # mask empty gt_boxes
    num_points_in_gt = roiaware_pool3d_utils.points_in_boxes_cpu(
        torch.from_numpy(points[:, :3]),
        torch.from_numpy(gt_boxes[:, :7])
    ).numpy().sum(axis=1)

    mask = (num_points_in_gt >= 1)
    gt_boxes_mask = gt_boxes_mask & mask
    return gt_boxes, points, gt_boxes_mask


def resolve_per_object_param(param, gt_names, num_values):
    """Per-box parameter lookup accepting either one setting for every class or a per-class dict.

    ROS and SN were class-blind: one interval, one offset, applied to every object. That is wrong
    in direction, not just magnitude - KITTI pedestrians are LONGER than nuScenes ones while its
    cars are much shorter, so a car-derived offset moves pedestrians the wrong way.

    A dict is keyed by class name. head-per-dataset configs carry prefixed names such as
    'nuscenes:car', so the bare suffix is tried too, and a 'DEFAULT' key covers the rest. Classes
    with no entry come back as NaN and are skipped by the caller, leaving those objects untouched.
    """
    n = len(gt_names) if gt_names is not None else 0
    if not isinstance(param, dict):
        row = np.asarray(param, dtype=np.float64).reshape(1, -1)
        return np.tile(row, (n, 1)) if n else row
    assert gt_names is not None, 'a per-class %s needs gt_names' % type(param).__name__
    lookup = {str(k): np.asarray(v, dtype=np.float64).ravel() for k, v in param.items()}
    out = np.full((n, num_values), np.nan)
    for i, name in enumerate(gt_names):
        key = str(name)
        val = lookup.get(key)
        if val is None and ':' in key:
            val = lookup.get(key.split(':', 1)[1])
        if val is None:
            val = lookup.get('DEFAULT')
        if val is not None:
            out[i] = val
    return out


def scale_pre_object(gt_boxes, points, gt_boxes_mask, scale_perturb, num_try=50,
                     gt_names=None):
    """Uniform per-object scaling (below). At or above loader_fast.SORTED_SCALE_MIN_POINTS points it runs
    _scale_pre_object_sorted, which returns the same arrays bit for bit with the same random draws (experiments_md
    20261205_02 §5c: 1.2-1.7x per sample on Waymo / LD / PandaSet / Lyft); ST3D_LOADER_FAST=0 keeps the full scan."""
    from .. import loader_fast
    if loader_fast.enabled() and len(points) >= loader_fast.SORTED_SCALE_MIN_POINTS:
        return _scale_pre_object_sorted(gt_boxes, points, gt_boxes_mask, scale_perturb, num_try, gt_names)
    return _scale_pre_object_full_scan(gt_boxes, points, gt_boxes_mask, scale_perturb, num_try, gt_names)


def _near_box(points, order, xs, extra, removed, box):
    """Ascending indices of the live points that roiaware's points_in_boxes_cpu could count inside `box`: an x-range of
    the sort taken before any point moved, plus every point moved since (`extra`), then x / y / z bounds written as
    NOT(> bound), so a NaN coordinate keeps a point a candidate wherever the kernel's own comparisons could still count
    it. The bounds are the box's half diagonal plus the kernel's 1 cm xy margin plus 5 cm, and dz / 2 + 5 cm."""
    finite_xy = np.isfinite(box[3]) and np.isfinite(box[4])
    r = 0.5 * np.hypot(box[3], box[4]) + 0.0142 + 0.05 if finite_xy else np.inf
    if np.isfinite(box[0]) and np.isfinite(r):
        idx = order[np.searchsorted(xs, box[0] - r, 'left'):np.searchsorted(xs, box[0] + r, 'right')]
    else:
        idx = order
    if len(extra):
        idx = np.concatenate([idx, extra])
    idx = np.unique(idx)
    idx = idx[~removed[idx]]
    sub = points[idx]
    with np.errstate(invalid='ignore'):
        ok = ~(np.abs(sub[:, 0] - box[0]) > r) & ~(np.abs(sub[:, 1] - box[1]) > r) & \
            ~(np.abs(sub[:, 2] - box[2]) > 0.5 * box[5] + 0.05)
    return idx[ok]


def _in_box(points, cand, box):
    """Indices among `cand` that points_in_boxes_cpu counts inside `box` (the kernel itself, on the candidates only)."""
    if not len(cand):
        return cand
    m = roiaware_pool3d_utils.points_in_boxes_cpu(points[cand, 0:3], np.expand_dims(box, axis=0)).squeeze(0)
    return cand[m > 0]


def _scale_pre_object_sorted(gt_boxes, points, gt_boxes_mask, scale_perturb, num_try=50, gt_names=None):
    """_scale_pre_object_full_scan with the same random draws, box order and arithmetic. Each box's point-in-box tests
    run on the points near it (an x-sort taken once), and the points to drop are flagged and removed once at the end
    instead of copying the whole cloud after each enlarged box. The caller's array is written in place up to the first
    enlarged box and returned as the same object when no box is enlarged, as the full scan does."""
    num_boxes = gt_boxes.shape[0]
    if not isinstance(scale_perturb, (list, tuple, np.ndarray, dict)):
        scale_perturb = [-scale_perturb, scale_perturb]
    bounds = resolve_per_object_param(scale_perturb, gt_names, 2)
    if bounds.shape[0] != num_boxes:
        bounds = np.tile(bounds.reshape(1, 2), (num_boxes, 1))
    scale_noises = np.empty((num_boxes, num_try))
    for k in range(num_boxes):
        lo, hi = bounds[k]
        scale_noises[k] = 1.0 if np.isnan(lo) else np.random.uniform(lo, hi, size=num_try)

    removed = np.zeros(len(points), dtype=bool)
    copied = False
    order = np.argsort(points[:, 0], kind='stable')
    xs = points[order, 0]
    moved = []
    for k in range(num_boxes):
        if gt_boxes_mask[k] == 0 or np.isnan(bounds[k, 0]):
            continue
        scl_box = copy.deepcopy(gt_boxes[k])
        scl_box = scl_box.reshape(1, -1).repeat([num_try], axis=0)
        scl_box[:, 3:6] = scl_box[:, 3:6] * scale_noises[k].reshape(-1, 1).repeat([3], axis=1)
        if num_boxes > 1:
            self_mask = np.ones(num_boxes, dtype=np.bool_)
            self_mask[k] = False
            iou_matrix = iou3d_nms_utils.boxes_bev_iou_cpu(scl_box, gt_boxes[self_mask])
            ious = np.max(iou_matrix, axis=1)
            no_conflict_mask = (ious == 0)
            if no_conflict_mask.sum() == 0:
                continue
            try_idx = no_conflict_mask.nonzero()[0][0]
        else:
            try_idx = 0

        extra = np.concatenate(moved) if moved else np.zeros(0, dtype=np.int64)
        inside = _in_box(points, _near_box(points, order, xs, extra, removed, gt_boxes[k]), gt_boxes[k])

        obj_points = points[inside]
        obj_center, lwh, ry = gt_boxes[k, 0:3], gt_boxes[k, 3:6], gt_boxes[k, 6]
        obj_points[:, 0:3] -= obj_center
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), -ry).squeeze(0)
        new_lwh = lwh * scale_noises[k][try_idx]
        obj_points[:, 0:3] = obj_points[:, 0:3] * scale_noises[k][try_idx]
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), ry).squeeze(0)
        obj_center[2] += (new_lwh[2] - lwh[2]) / 2
        obj_points[:, 0:3] += obj_center
        points[inside] = obj_points
        gt_boxes[k, 3:6] = new_lwh
        if len(inside):
            moved.append(inside)

        if scale_noises[k][try_idx] > 1:
            # the full scan: keep = NOT xor(inside before, inside after), then `points = points[keep]` (always a copy)
            extra = np.concatenate(moved) if moved else np.zeros(0, dtype=np.int64)
            dst = _in_box(points, _near_box(points, order, xs, extra, removed, gt_boxes[k]), gt_boxes[k])
            gone = np.setxor1d(inside, dst, assume_unique=True)
            if not copied:
                points = points.copy()
                copied = True
            removed[gone] = True
    if not copied:
        return points, gt_boxes
    return points[~removed], gt_boxes


def _scale_pre_object_full_scan(gt_boxes, points, gt_boxes_mask, scale_perturb, num_try=50,
                                gt_names=None):
    """
    uniform sacle object with given range
    Args:
        gt_boxes: (N, 7) under unified coordinates
        points: (M, 3 + C) points in lidar
        gt_boxes_mask: (N), boolen mask for
        scale_perturb:
        num_try:
    Returns:
    """
    num_boxes = gt_boxes.shape[0]
    if not isinstance(scale_perturb, (list, tuple, np.ndarray, dict)):
        scale_perturb = [-scale_perturb, scale_perturb]

    # boxes wise scale ratio, one [lo, hi] per box so the interval can differ by class
    bounds = resolve_per_object_param(scale_perturb, gt_names, 2)
    if bounds.shape[0] != num_boxes:
        bounds = np.tile(bounds.reshape(1, 2), (num_boxes, 1))
    scale_noises = np.empty((num_boxes, num_try))
    for k in range(num_boxes):
        lo, hi = bounds[k]
        scale_noises[k] = 1.0 if np.isnan(lo) else np.random.uniform(lo, hi, size=num_try)
    for k in range(num_boxes):
        if gt_boxes_mask[k] == 0 or np.isnan(bounds[k, 0]):
            continue

        scl_box = copy.deepcopy(gt_boxes[k])
        scl_box = scl_box.reshape(1, -1).repeat([num_try], axis=0)
        scl_box[:, 3:6] = scl_box[:, 3:6] * scale_noises[k].reshape(-1, 1).repeat([3], axis=1)

        # detect conflict
        # [num_try, N-1]
        if num_boxes > 1:
            self_mask = np.ones(num_boxes, dtype=np.bool_)
            self_mask[k] = False
            iou_matrix = iou3d_nms_utils.boxes_bev_iou_cpu(scl_box, gt_boxes[self_mask])
            ious = np.max(iou_matrix, axis=1)
            no_conflict_mask = (ious == 0)
            # all trys have conflict with other gts
            if no_conflict_mask.sum() == 0:
                continue

            # scale points and assign new box
            try_idx = no_conflict_mask.nonzero()[0][0]
        else:
            try_idx = 0

        point_masks = roiaware_pool3d_utils.points_in_boxes_cpu(
            points[:, 0:3],np.expand_dims(gt_boxes[k], axis=0)).squeeze(0)

        obj_points = points[point_masks > 0]
        obj_center, lwh, ry = gt_boxes[k, 0:3], gt_boxes[k, 3:6], gt_boxes[k, 6]

        # relative coordinates
        obj_points[:, 0:3] -= obj_center
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), -ry).squeeze(0)
        new_lwh = lwh * scale_noises[k][try_idx]

        obj_points[:, 0:3] = obj_points[:, 0:3] * scale_noises[k][try_idx]
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), ry).squeeze(0)
        # calculate new object center to avoid object float over the road
        obj_center[2] += (new_lwh[2] - lwh[2]) / 2
        obj_points[:, 0:3] += obj_center
        points[point_masks > 0] = obj_points
        gt_boxes[k, 3:6] = new_lwh

        # if enlarge boxes, remove bg points
        if scale_noises[k][try_idx] > 1:
            points_dst_mask = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, 0:3],
                                                                        np.expand_dims(gt_boxes[k],
                                                                                       axis=0)).squeeze(0)

            keep_mask = ~np.logical_xor(point_masks, points_dst_mask)
            points = points[keep_mask]

    return points, gt_boxes


def normalize_object_size(boxes, points, boxes_mask, size_res, gt_names=None):
    """
    :param boxes: (N, 7) under unified boxes
    :param points: (N, 3 + C)
    :param boxes_mask
    :param size_res: (3) [l, w, h], or a per-class dict of those
    :param gt_names: (N) class names, required when size_res is a per-class dict
    :return:
    """
    points = copy.deepcopy(points)
    boxes = copy.deepcopy(boxes)
    res = resolve_per_object_param(size_res, gt_names, 3)
    if res.shape[0] != boxes.shape[0]:
        res = np.tile(res.reshape(1, 3), (boxes.shape[0], 1))
    for k in range(boxes.shape[0]):
        # skip boxes that not need to normalize, and classes with no entry in a per-class size_res
        if boxes_mask[k] == 0 or np.isnan(res[k, 0]):
            continue
        masks = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, 0:3], boxes[k:k+1]).squeeze(0)
        obj_points = points[masks > 0]
        obj_center, lwh, ry = boxes[k, 0:3], boxes[k, 3:6], boxes[k, 6]
        obj_points[:, 0:3] -= obj_center
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), -ry).squeeze(0)
        new_lwh = lwh + res[k]
        # skip boxes that shift to have negative
        if (new_lwh < 0).any():
            boxes_mask[k] = False
            continue
        scale_lwh = new_lwh / lwh

        obj_points[:, 0:3] = obj_points[:, 0:3] * scale_lwh
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), ry).squeeze(0)
        # calculate new object center to avoid object float over the road
        obj_center[2] += res[k][2] / 2

        obj_points[:, 0:3] += obj_center
        points[masks > 0] = obj_points
        boxes[k, 3:6] = new_lwh

        # if enlarge boxes, remove bg points
        if (res[k] > 0).any():        # this box was enlarged, so drop the background it swallowed
            points_dst_mask = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, 0:3],
                                                                        np.expand_dims(boxes[k],
                                                                                       axis=0)).squeeze(0)

            keep_mask = ~np.logical_xor(masks, points_dst_mask)
            points = points[keep_mask]

    return points, boxes


def rotate_objects(gt_boxes, points, gt_boxes_mask, rotation_perturb, prob, num_try=50):
    """

    Args:
        gt_boxes: [N, 7] (x, y, z, dx, dy, dz, heading) on unified coordinate
        points: [M]
        gt_boxes_mask: [N] bool
        rotation_perturb: ratation noise parameter
        prob: prob to random rotate object
        num_try: times to try rotate one object
    Returns:

    """
    num_boxes = gt_boxes.shape[0]
    if not isinstance(rotation_perturb, (list, tuple, np.ndarray)):
        rotation_perturb = [-rotation_perturb, rotation_perturb]

    # with prob to rotate each object
    rot_mask = np.random.uniform(0, 1, size=[num_boxes]) < prob

    # generate random ratate noise for each boxes
    rot_noise = np.random.uniform(rotation_perturb[0], rotation_perturb[1], size=[num_boxes, num_try])

    for idx in range(num_boxes):
        # don't need to rotate this object
        if (not rot_mask[idx]) or (not gt_boxes_mask[idx]):
            continue

        # generate rotated boxes num_try times
        rot_box = copy.deepcopy(gt_boxes[idx])
        # [num_try, 7]
        rot_box = rot_box.reshape(1, -1).repeat([num_try], axis=0)
        rot_box[:, 6] += rot_noise[idx]

        # detect conflict
        # [num_try, N-1]
        if num_boxes > 1:
            self_mask = np.ones(num_boxes, dtype=np.bool_)
            self_mask[idx] = False
            iou_matrix = iou3d_nms_utils.boxes_bev_iou_cpu(rot_box, gt_boxes[self_mask])
            ious = np.max(iou_matrix, axis=1)
            no_conflict_mask = (ious == 0)
            # all trys have conflict with other gts
            if no_conflict_mask.sum() == 0:
                continue

            # rotate points and assign new box
            try_idx = no_conflict_mask.nonzero()[0][0]
        else:
            try_idx = 0

        point_masks = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, 0:3],
                                                                np.expand_dims(gt_boxes[idx], axis=0)).squeeze(0)

        object_points = points[point_masks > 0]
        object_center = gt_boxes[idx][0:3]
        object_points[:, 0:3] -= object_center

        object_points = common_utils.rotate_points_along_z(object_points[np.newaxis, :, :],
                                                           np.array([rot_noise[idx][try_idx]]))[0]

        object_points[:, 0:3] += object_center
        points[point_masks > 0] = object_points

        # remove bg points that lie the position we want to place object
        points_dst_mask = roiaware_pool3d_utils.points_in_boxes_cpu(points[:, 0:3],
                                                                    np.expand_dims(rot_box[try_idx], axis=0)).squeeze(0)

        keep_mask = ~np.logical_xor(point_masks, points_dst_mask)
        points = points[keep_mask]

        gt_boxes[idx] = rot_box[try_idx]

    return gt_boxes, points
