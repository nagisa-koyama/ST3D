"""Exactness and speed of a prefiltered points_in_boxes_cpu for few boxes (experiments_md 20261003_14; user 2026-12-05
「プロファイリングして高速化すれば実験効率があがる」). CPU.

loader_profile.py (38440, 38442) found pcdet's per-box augmentation loops to cost 28-71% of a training sample on the
PandaSet / Waymo loaders: random_object_scaling (augmentor_utils.scale_pre_object) calls
roiaware_pool3d_utils.points_in_boxes_cpu twice PER BOX on ALL points (up to 411k). The candidate here first keeps the
points whose coordinates cannot exclude them from the box (a square of half-side = half the box diagonal + the kernel's
1 cm margin + 5 cm, and |dz| <= dz / 2 + 5 cm, written as NOT(> bound) so NaN points / boxes stay candidates as the
kernel would treat them), then runs the same kernel on those points only. The mask is the kernel's own on every point.

    python analysis/fast_box_mask_check.py unit
    python analysis/fast_box_mask_check.py pipeline <n_frames> <cfg> <block> [<cfg> <block> ...]

unit: random and adversarial inputs (points on and around box faces, NaN / inf coordinates and boxes, zero and negative
sizes, float32 and float64 points, 0 points), candidate == kernel exactly.
pipeline: each config's training sample at the same seed with the kernel and with the candidate patched in (both calls
of scale_pre_object and every other single-box caller of the module function), every output array compared exactly over
n frames; then seconds per sample, warm cache, for each. Exit 1 on any difference.
"""
import sys
import time

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils as rp  # noqa: E402

KERNEL = rp.points_in_boxes_cpu
MAX_BOXES = 4          # above this the per-box prefilter costs about what the kernel does: use the kernel
MIN_POINTS = 2048


def candidate(points, boxes):
    if not (isinstance(points, np.ndarray) and isinstance(boxes, np.ndarray)) or not 0 < len(boxes) <= MAX_BOXES \
            or len(points) < MIN_POINTS:
        return KERNEL(points, boxes)
    assert boxes.shape[1] == 7 and points.shape[1] == 3
    keep = np.zeros(len(points), dtype=bool)
    for b in boxes:
        r = 0.5 * np.hypot(b[3], b[4]) + 0.0142 + 0.05
        with np.errstate(invalid='ignore'):
            near = ~(np.abs(points[:, 0] - b[0]) > r)
        idx = np.flatnonzero(near)
        sub = points[idx]
        with np.errstate(invalid='ignore'):
            ok = ~(np.abs(sub[:, 1] - b[1]) > r) & ~(np.abs(sub[:, 2] - b[2]) > 0.5 * b[5] + 0.05)
        keep[idx[ok]] = True
    out = np.zeros((len(boxes), len(points)), dtype=np.int32)
    idx = np.flatnonzero(keep)
    if len(idx):
        out[:, idx] = KERNEL(points[idx], boxes)
    return out


def _near(points, order, xs, extra, removed, box, scale):
    """Ascending indices of the live points that the kernel could count inside `box` scaled by `scale`: an x-range of the
    sort taken before any point moved, plus every point moved since (`extra`), then the y / z bounds written as NOT(>)
    so NaN coordinates stay candidates exactly where the kernel could still count them."""
    r = (0.5 * np.hypot(box[3], box[4]) * scale + 0.0142 + 0.05) if np.isfinite(box[3:5]).all() else np.inf
    if np.isfinite(box[0]) and np.isfinite(r):
        lo, hi = np.searchsorted(xs, box[0] - r, 'left'), np.searchsorted(xs, box[0] + r, 'right')
        idx = order[lo:hi]
    else:
        idx = order
    if len(extra):
        idx = np.concatenate([idx, extra])
    idx = np.unique(idx)
    idx = idx[~removed[idx]]
    sub = points[idx]
    with np.errstate(invalid='ignore'):
        zlim = 0.5 * box[5] * scale + 0.05
        ok = ~(np.abs(sub[:, 0] - box[0]) > r) & ~(np.abs(sub[:, 1] - box[1]) > r) & ~(np.abs(sub[:, 2] - box[2]) > zlim)
    return idx[ok]


def scale_pre_object_fast(gt_boxes, points, gt_boxes_mask, scale_perturb, num_try=50, gt_names=None):
    """augmentor_utils.scale_pre_object with the same random draws, order and results, but each box's point-in-box tests
    run on the points near it (an x-sort taken once) and removals are flagged, then applied once at the end, instead of
    rewriting the whole cloud per enlarged box. The caller's array is written in place up to the first removal, as the
    original does, and returned as the same object when nothing is removed."""
    from pcdet.datasets.augmentor.augmentor_utils import resolve_per_object_param
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils
    import copy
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

    pts = points
    removed = np.zeros(len(pts), dtype=bool)
    copied = False
    order = np.argsort(pts[:, 0], kind='stable')
    xs = pts[order, 0]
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
        cand = _near(pts, order, xs, extra, removed, gt_boxes[k], 1.0)
        m = KERNEL(pts[cand, 0:3], np.expand_dims(gt_boxes[k], axis=0)).squeeze(0) if len(cand) else \
            np.zeros(0, dtype=np.int32)
        inside = cand[m > 0]

        obj_points = pts[inside]
        obj_center, lwh, ry = gt_boxes[k, 0:3], gt_boxes[k, 3:6], gt_boxes[k, 6]
        obj_points[:, 0:3] -= obj_center
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), -ry).squeeze(0)
        new_lwh = lwh * scale_noises[k][try_idx]
        obj_points[:, 0:3] = obj_points[:, 0:3] * scale_noises[k][try_idx]
        obj_points = common_utils.rotate_points_along_z(np.expand_dims(obj_points, axis=0), ry).squeeze(0)
        obj_center[2] += (new_lwh[2] - lwh[2]) / 2
        obj_points[:, 0:3] += obj_center
        pts[inside] = obj_points
        gt_boxes[k, 3:6] = new_lwh
        if len(inside):
            moved.append(inside)

        if scale_noises[k][try_idx] > 1:
            extra = np.concatenate(moved) if moved else np.zeros(0, dtype=np.int64)
            cand2 = _near(pts, order, xs, extra, removed, gt_boxes[k], 1.0)
            m2 = KERNEL(pts[cand2, 0:3], np.expand_dims(gt_boxes[k], axis=0)).squeeze(0) if len(cand2) else \
                np.zeros(0, dtype=np.int32)
            dst = cand2[m2 > 0]
            drop = np.setdiff1d(dst, inside, assume_unique=True)
            src_only = np.setdiff1d(inside, dst, assume_unique=True)
            gone = np.union1d(drop, src_only)          # keep = NOT xor(src, dst): in exactly one of the two masks goes
            if len(gone):
                if not copied:                          # the original's first `points = points[keep]` makes a copy
                    pts = pts.copy()
                    copied = True
                removed[gone] = True
            elif not copied:
                pts = pts.copy()                        # the original copies on every enlarged box, removals or not
                copied = True
    if not copied:
        return pts, gt_boxes
    return pts[~removed], gt_boxes


def unit():
    rng = np.random.default_rng(0)
    bad = 0
    cases = 0
    inside = 0
    for t in range(400):
        nb = int(rng.integers(1, MAX_BOXES + 1))
        boxes = np.c_[rng.uniform(-60, 60, (nb, 2)), rng.uniform(-2, 2, nb), rng.uniform(0.2, 12, (nb, 3)),
                      rng.uniform(-np.pi, np.pi, nb)]
        if t % 10 == 1:
            boxes[0, rng.integers(0, 7)] = np.nan
        if t % 10 == 2:
            boxes[0, 3 + rng.integers(0, 3)] = rng.choice([0.0, -1.0, np.inf])
        if t % 10 == 3:
            boxes[0, rng.integers(0, 3)] = np.inf
        n = int(rng.choice([MIN_POINTS, 5000, 60000]))
        pts = np.c_[rng.uniform(-70, 70, (n, 2)), rng.uniform(-4, 4, n)]
        # points exactly on and just around each box's faces and corners, in the box frame
        for b in boxes:
            if not np.isfinite(b).all():
                continue
            m = 600
            u = rng.choice([-0.5, 0.5], (m, 3)) * b[3:6] * rng.choice([1.0, 1 - 1e-7, 1 + 1e-7, 1.002], (m, 3))
            u[:, :2] += rng.choice([0.0, 0.01, -0.01, 0.00999], (m, 2)) * np.sign(u[:, :2])
            c, s = np.cos(b[6]), np.sin(b[6])
            pts[:m] = np.c_[u[:, 0] * c - u[:, 1] * s + b[0], u[:, 0] * s + u[:, 1] * c + b[1], u[:, 2] + b[2]]
            pts = np.roll(pts, m, axis=0)
        if t % 7 == 0:
            pts[rng.integers(0, n, 50), rng.integers(0, 3, 50)] = rng.choice([np.nan, np.inf, -np.inf], 50)
        for p in (pts, pts.astype(np.float32)):
            cases += 1
            a, b2 = KERNEL(p, boxes), candidate(p, boxes)
            inside += int(a.sum())
            if not (a.dtype == b2.dtype and a.shape == b2.shape and np.array_equal(a, b2)):
                bad += 1
                print('MISMATCH case %d: %d points differ' % (t, int((a != b2).sum())))
    empty = candidate(np.zeros((0, 3)), np.ones((1, 7)))
    print('unit: %d cases, %d mismatches, %d point-in-box hits by the kernel (face / corner / margin / NaN / inf '
          'points included); 0 points -> %s %s' % (cases, bad, inside, empty.shape, empty.dtype))
    return bad


def pipeline(n, pairs, what='mask'):
    import random
    from loader_profile import build
    from pcdet.datasets.augmentor import augmentor_utils as au
    orig_scale = au.scale_pre_object
    bad = 0
    for cfg_path, block in pairs:
        ds, _ = build(cfg_path, block)
        total = len(ds)
        idx = list(range(0, total, max(1, total // n)))[:n]

        def run(patched):
            if what == 'mask':
                rp.points_in_boxes_cpu = candidate if patched else KERNEL
            else:
                au.scale_pre_object = scale_pre_object_fast if patched else orig_scale
            outs, t0 = [], time.time()
            for i in idx:
                np.random.seed(1000 + i)
                random.seed(1000 + i)
                d = ds[i]
                outs.append(d if isinstance(d, tuple) else (d,))     # a paired (distillation) sample: both streams
            rp.points_in_boxes_cpu = KERNEL
            au.scale_pre_object = orig_scale
            return outs, (time.time() - t0) / len(idx)
        ref, _ = run(False)                     # also warms the page cache
        ref2, t_k = run(False)
        new, t_c = run(True)
        diff = []
        streams = [(i, s, a, a2, b) for i, ta, ta2, tb in zip(idx, ref, ref2, new)
                   for s, (a, a2, b) in enumerate(zip(ta, ta2, tb))]
        assert all(len(ta) == len(tb) for ta, tb in zip(ref, new))
        for i, s, a, a2, b in streams:
            for k in sorted(set(a) | set(b)):
                va, vb = a.get(k), b.get(k)
                if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
                    same = isinstance(va, np.ndarray) and isinstance(vb, np.ndarray) and va.dtype == vb.dtype \
                        and np.array_equal(va, vb, equal_nan=va.dtype.kind == 'f')
                else:
                    same = repr(va) == repr(vb)
                if not same:
                    diff.append('%d.%d:%s' % (i, s, k))
            if not np.array_equal(a['points'], a2['points']):
                diff.append('%d.%d:REFERENCE-NOT-REPRODUCIBLE' % (i, s))
        bad += len(diff)
        print('pipeline[' + what + '] %s [%s]: %d frames (%d streams), %s; s per sample (warm) original %.3f, fast %.3f (x%.2f)'
              % (cfg_path, block, len(idx), len(streams), 'ALL EQUAL' if not diff else 'DIFFER ' + ', '.join(diff[:10]),
                 t_k, t_c, t_k / t_c))
    return bad


def unit_scale():
    """scale_pre_object_fast against the original on synthetic scenes: many boxes, some touching, scales both ways, NaN
    points, the caller's array side effects and object identity included."""
    from pcdet.datasets.augmentor import augmentor_utils as au
    rng = np.random.default_rng(1)
    bad = moved_total = removed_total = 0
    for t in range(300):
        nb = int(rng.integers(1, 30))
        boxes = np.c_[rng.uniform(-40, 40, (nb, 2)), rng.uniform(-1, 1, nb), rng.uniform(0.5, 5, (nb, 3)),
                      rng.uniform(-np.pi, np.pi, nb)]
        if t % 5 == 0 and nb > 1:                     # a box touching the previous one
            boxes[1, :2] = boxes[0, :2] + [0.5 * (boxes[0, 3] + boxes[1, 3]) + 0.005, 0]
            boxes[1, 6] = boxes[0, 6] = 0.0
        n = int(rng.choice([500, 5000, 40000]))
        bg = np.c_[rng.uniform(-45, 45, (n, 2)), rng.uniform(-2, 2, n)]
        obj = []
        for b in boxes:                                # dense points inside and just around each box
            u = rng.uniform(-0.6, 0.6, (300, 3)) * b[3:6]
            c, s_ = np.cos(b[6]), np.sin(b[6])
            obj.append(np.c_[u[:, 0] * c - u[:, 1] * s_ + b[0], u[:, 0] * s_ + u[:, 1] * c + b[1], u[:, 2] + b[2]])
        pts = np.r_[bg, np.concatenate(obj)]
        pts = np.c_[pts, rng.uniform(0, 1, len(pts))].astype(rng.choice([np.float32, np.float64]))
        rng.shuffle(pts)
        if t % 7 == 0:
            pts[rng.integers(0, len(pts), 20), 2] = np.nan
        mask = rng.uniform(size=nb) > 0.1
        sp = [rng.choice([0.8, 0.95, 1.0]), rng.choice([1.0, 1.05, 1.25])]
        a_pts, a_box = pts.copy(), boxes.copy()
        b_pts, b_box = pts.copy(), boxes.copy()
        seed = 1000 + t
        np.random.seed(seed)
        ra, rb_ = au.scale_pre_object(a_box, a_pts, mask, sp)
        np.random.seed(seed)
        fa, fb = scale_pre_object_fast(b_box, b_pts, mask, sp)
        same = (np.array_equal(ra, fa, equal_nan=True) and ra.dtype == fa.dtype and np.array_equal(rb_, fb)
                and np.array_equal(a_pts, b_pts, equal_nan=True) and np.array_equal(a_box, b_box)
                and (ra is a_pts) == (fa is b_pts))
        moved_total += int((~np.isclose(rb_[:, 3], boxes[:, 3])).sum())
        removed_total += len(pts) - len(ra)
        if not same:
            bad += 1
            print('SCALE MISMATCH case %d: lens %d / %d' % (t, len(ra), len(fa)))
    print('unit_scale: 300 cases, %d mismatches; %d boxes rescaled, %d points removed in total (outputs, caller array '
          'side effects, gt_boxes and returned-object identity compared)' % (bad, moved_total, removed_total))
    return bad


if __name__ == '__main__':
    if sys.argv[1] == 'unit_scale':
        sys.exit(1 if unit_scale() else 0)
    if sys.argv[1] == 'pipeline_scale':
        a = sys.argv[3:]
        sys.exit(1 if pipeline(int(sys.argv[2]), list(zip(a[0::2], a[1::2])), 'scale') else 0)
    if sys.argv[1] == 'unit':
        sys.exit(1 if unit() else 0)
    a = sys.argv[3:]
    sys.exit(1 if pipeline(int(sys.argv[2]), list(zip(a[0::2], a[1::2]))) else 0)
