"""TRAIN_FACTOR_SWAP on Waymo (ANALYSIS, training only; absent = unchanged): set ONE generative factor of the Waymo
TRAINING data to its nuScenes value, for the factor-swap oracles of the nuScenes -> Waymo direction (FACTOR-SWAP N->W;
the Waymo port of pcdet/datasets/kitti/kitti_factor_swap.py, experiments_md 20261003_05 §5 item 24).

The contribution of a factor is AP(Waymo oracle) - AP(factor-swap oracle), both scored on UNPERTURBED Waymo val; the key
is read only when the dataset is in training mode, and the configs set it on DATA_CONFIG only (evaluation reads
DATA_CONFIG_TAR). Every draw is seeded by the frame id (and the arm), so a frame is cut the same way in every epoch: the
swapped training set is a fixed dataset, like a recorded one. Exactly one arm per config:

  PITCH_DEG: d | [d1, d2, ...], PITCH_PROB: [p1, p2, ...], PIVOT: [x, y, z]
      Point AND box arm: rotate the points and the GT box centres about the lateral (y) axis through PIVOT, the Waymo
      TOP lidar's position in the vehicle frame (x forward, z up; from the TOP extrinsic), d > 0 raising the points
      ahead (kitti_factor_swap.pitch_xyz's sign: a flat ground then rises ahead by d degrees). Boxes stay upright;
      their yaw and size are unchanged. A list draws one angle per frame with PITCH_PROB; points and boxes of a frame
      draw the same angle. Applied on the stored cloud and boxes, before SHIFT_COOR.
  GT_DIM_SCALE: {Car: f, Pedestrian: f, ...}
      Label arm: multiply dx, dy, dz of the GT boxes whose MODEL class (the Waymo name through the dataset -> model
      ontology map, e.g. Vehicle -> Car) is named by f, keeping each box's BOTTOM where it is. Points are untouched.
  GT_IGNORE_BY_RANGE: {CLASS: <model class>, EDGES: [...], KEEP: [...]}
      Label arm: a box of CLASS (model name) in horizontal-radius bin b stays supervised with probability KEEP[b];
      otherwise its label becomes IGNORE_CLASS_LABEL (-99), which CenterHead turns into a zero-weight footprint. Labels
      reach prepare_data as gt_classes / gt_scores computed from the MODEL names (kitti_factor_swap.ignore_labels
      indexes class_names by name: Waymo's raw 'Vehicle' is not a model class, so raw names would make every Car -99).
  GT_IGNORE_RANDOM: {CLASS: <model class>, KEEP: k}                       (R7r, item 42c; on PandaSet / Lyft too)
      Label arm, the random twin of GT_IGNORE_BY_RANGE: a box of CLASS stays supervised with probability KEEP whatever
      its range; otherwise its label becomes IGNORE_CLASS_LABEL (-99), by the same route and in the same place as
      GT_IGNORE_BY_RANGE (gt_classes / gt_scores from MODEL names; random_ignore_labels below). One uniform per box, in
      the loader's box order, from the frame key and the arm (frame_rng(frame, 'GT_IGNORE_RANDOM')), so a frame drops the
      same boxes in every epoch and at every training seed; KEEP 1 is the identity (draws are in [0, 1)).
  REGION_THIN: {SIDE: foreground | background, KEEP: f}, BOX_MARGIN: m
      Point arm with boxes: OSENS-2's region thinning (osens2_utils.perturb) on the training cloud, with every box the
      loader keeps (all Waymo classes but 'unknown'), after SHIFT_COOR, points and boxes in the same frame.
  REFLECTION_DROP: {MODE: threshold | random, E: {...}, T: {...}, Q: {...}, TOP_CALIB: <top_calib.pkl>}
      Point arm (R11 / R11r, item 35g) on the TOP lidar's returns only (side lidars untouched): the share E per range
      bin and height class that a nuScenes-like sensor would lose (pcdet/datasets/reflection_drop.py), classified about
      the TOP's position (the segment's TOP extrinsic translation) in the vehicle frame, on the stored cloud before
      SHIFT_COOR; the mask is applied in finish(), with the differential recount below.
  INTENSITY_MAP: {TABLES: npz}                                            (item 72; PandaSet too, through ARMS)
      Intensity arm on the stored cloud after the loader's tanh, before SHIFT_COOR: the intensity column mapped onto
      nuScenes' per-range-ring distribution (pcdet/datasets/intensity_swap.py). Points (elongation included), boxes,
      labels and the stored box counts are untouched.
  GT_KEEP_LENGTH: {CLASS: <model class>, MIN: a, MAX: b}                  (item 189; Waymo only)
      Label arm, the class definition: a box of CLASS whose recorded length dx is not in [a, b) metres loses its label and
      becomes BACKGROUND (removed from names, boxes and stored counts; not -99), because nuScenes' rows train on trucks and
      buses as background. Applied to the recorded boxes, before any augmentation; points and other classes are untouched.
  ACCUMULATED_TOP: {DIR: <clouds of analysis/item193_accumulated_top.py>, ARM: broken | surfaces}      (item 193; Waymo only)
      Point arm, what accumulation does to training clouds that are scored on single ones: the TOP lidar's points replaced by as many
      points of the accumulated TOP clouds (per labelled object and per 1.5 m of range), stored once per frame. `broken`: on the
      surfaces that the recorded cloud scans, on a line or between two; `surfaces`: on every surface. Side lidars, boxes and labels
      are untouched; a box that the redraw empties is dropped by the differential recount below.

Waymo's stored num_points_in_gt (all returns, all five lidars) drives prepare_data's zero-point filter. An arm that can
EMPTY a box gets a differential recount (recount_emptied): a box is dropped exactly when the oracle drops it (stored
count < 1) or when the arm emptied it (>= 1 point of the loaded cloud inside it before the arm, none after). A plain
recount (None) would also drop the boxes that are empty in the first-return cloud already and that the oracle trains
on, a second change against the oracle. Foreground REGION_THIN gets it (background thinning keeps every point inside
the enlarged boxes, so it cannot empty one); PITCH_DEG (rigid: points move with their box) and
GT_DIM_SCALE (the box definition, on the objects the oracle trains on) keep the stored count (the target dump measures
how many boxes either would empty). REFLECTION_DROP gets the differential recount too.
"""
import numpy as np

from ..kitti.kitti_factor_swap import frame_rng, ignore_labels, pitch_of, pitch_xyz, radius_bin, region_thin  # noqa: F401

ARMS = ('PITCH_DEG', 'GT_DIM_SCALE', 'GT_IGNORE_BY_RANGE', 'REGION_THIN', 'REFLECTION_DROP', 'GT_IGNORE_RANDOM',
        'INTENSITY_MAP', 'GT_KEEP_LENGTH', 'ACCUMULATED_TOP')
ACCUMULATED_TOP_ARMS, ACCUMULATED_TOP_STEP = ('broken', 'surfaces'), 0.004     # item193_accumulated_top.py: ARMS and STEP (metres)
ALLOWED_KEYS = ARMS + ('PITCH_PROB', 'PIVOT', 'BOX_MARGIN')
LABEL_ARM_CLASS = ('GT_IGNORE_BY_RANGE', 'GT_IGNORE_RANDOM', 'GT_KEEP_LENGTH')     # label arms keyed by one MODEL class (CLASS)
# Keys that change the Waymo training cloud or labels in another way; a factor-swap row changes one factor only.
EXCLUSIVE_DATASET_KEYS = ('RING_PATTERN', 'TRAIN_TOP_THIN', 'LIT_TRANSLATED', 'BEAM_DROP', 'BEAM_DISTILL',
                          'USE_PSEUDO_LABEL')


def arm_of(cfg):
    unknown = [k for k in cfg.keys() if k not in ALLOWED_KEYS]
    assert not unknown, 'TRAIN_FACTOR_SWAP on Waymo takes only %s, got %s' % (ALLOWED_KEYS, unknown)
    set_arms = [k for k in ARMS if cfg.get(k, None) is not None]
    assert len(set_arms) == 1, 'TRAIN_FACTOR_SWAP takes exactly one of %s, got %s' % (ARMS, set_arms)
    arm = set_arms[0]
    if arm == 'PITCH_DEG':
        assert cfg.get('PIVOT', None) is not None and len(cfg['PIVOT']) == 3, 'PITCH_DEG on Waymo needs PIVOT [x, y, z]'
    if arm == 'REGION_THIN':
        assert cfg.get('BOX_MARGIN', None) is not None, 'REGION_THIN needs BOX_MARGIN'
    if arm == 'REFLECTION_DROP':
        from ..reflection_drop import check_cfg
        check_cfg(cfg['REFLECTION_DROP'])
    if arm == 'INTENSITY_MAP':
        from ..intensity_swap import check_cfg as check_intensity_cfg
        check_intensity_cfg(cfg['INTENSITY_MAP'])
    if arm == 'GT_IGNORE_RANDOM':
        sub = cfg['GT_IGNORE_RANDOM']
        assert set(sub.keys()) == {'CLASS', 'KEEP'}, 'GT_IGNORE_RANDOM takes CLASS and KEEP only, got %s' % list(sub)
        assert isinstance(sub['CLASS'], str), 'GT_IGNORE_RANDOM.CLASS is one model class name'
        keep = sub['KEEP']
        assert np.isscalar(keep) and not isinstance(keep, (bool, str)) and 0.0 <= float(keep) <= 1.0, \
            'GT_IGNORE_RANDOM.KEEP is one probability in [0, 1], got %r' % (keep,)
    if arm == 'GT_KEEP_LENGTH':
        sub = cfg['GT_KEEP_LENGTH']
        assert set(sub.keys()) == {'CLASS', 'MIN', 'MAX'}, 'GT_KEEP_LENGTH takes CLASS, MIN and MAX, got %s' % list(sub)
        assert isinstance(sub['CLASS'], str) and 0.0 <= float(sub['MIN']) < float(sub['MAX']), \
            'GT_KEEP_LENGTH needs one model class and 0 <= MIN < MAX metres, got %s' % dict(sub)
    if arm == 'ACCUMULATED_TOP':
        sub = cfg['ACCUMULATED_TOP']
        assert set(sub.keys()) == {'DIR', 'ARM'} and sub['ARM'] in ACCUMULATED_TOP_ARMS, \
            'ACCUMULATED_TOP takes DIR and ARM (one of %s), got %s' % (ACCUMULATED_TOP_ARMS, dict(sub))
    return arm


def label_arm_classes(cfg):
    """The MODEL class names a factor-swap config names (GT_DIM_SCALE keys, the label arms' CLASS)."""
    named = list(cfg.get('GT_DIM_SCALE', None) or {})
    for arm in LABEL_ARM_CLASS:
        if cfg.get(arm, None) is not None:
            named.append(cfg[arm]['CLASS'])
    return named


def check_dataset_cfg(dataset_cfg, class_names):
    """The loader settings a factor-swap row may not combine with (asserted on the first training item)."""
    swap = dataset_cfg['TRAIN_FACTOR_SWAP']
    arm_of(swap)
    assert (dataset_cfg.get('MAX_SWEEPS', 1) or 1) <= 1, 'TRAIN_FACTOR_SWAP acts on one stored scan (MAX_SWEEPS <= 1)'
    both = [k for k in EXCLUSIVE_DATASET_KEYS if dataset_cfg.get(k, None)]
    assert not both, 'TRAIN_FACTOR_SWAP and %s both set' % both
    # __getitem__'s FOV crop filters gt_names / gt_boxes / num_points_in_gt but not the ignore arm's gt_classes.
    assert not dataset_cfg.get('FOV_POINTS_ONLY', False), 'TRAIN_FACTOR_SWAP is for the 360-degree Waymo cloud'
    if swap.get('REFLECTION_DROP', None) is not None:
        assert swap['REFLECTION_DROP'].get('TOP_CALIB', None), 'REFLECTION_DROP on Waymo needs TOP_CALIB (TOP position)'
        assert dataset_cfg.get('LIDAR_INDICES', None) is None or 0 in dataset_cfg['LIDAR_INDICES'], \
            'REFLECTION_DROP acts on the TOP lidar, which LIDAR_INDICES leaves out'
    if swap.get('ACCUMULATED_TOP', None) is not None:
        assert dataset_cfg.get('LIDAR_INDICES', None) is None, 'ACCUMULATED_TOP keeps the side lidars; drop LIDAR_INDICES'
        assert not any(dataset_cfg.get('SHIFT_COOR', None) or [0]), 'ACCUMULATED_TOP stores clouds in the vehicle frame (no SHIFT_COOR)'
        used = list(dataset_cfg['POINT_FEATURE_ENCODING']['used_feature_list'])
        assert used == ['x', 'y', 'z'], 'ACCUMULATED_TOP stores x, y, z only, the model reads %s' % used
    assert not any(':' in c for c in class_names), 'TRAIN_FACTOR_SWAP expects plain model class names, not multi-head'
    named = label_arm_classes(swap)
    missing = [c for c in named if c not in class_names]
    assert not missing, 'TRAIN_FACTOR_SWAP names %s, which are not model classes %s' % (missing, class_names)


def random_ignore_labels(names_model, class_names, cfg, frame_id):
    """(gt_classes, gt_scores) of GT_IGNORE_RANDOM, by GT_IGNORE_BY_RANGE's route (kitti_factor_swap.ignore_labels): model
    class index + 1, IGNORE_CLASS_LABEL for a CLASS box whose draw u >= KEEP (and as the placeholder for names outside
    class_names, which prepare_data's class filter removes). u is box i's entry of one uniform stream per frame and arm,
    so box i's draw does not depend on the boxes after it, on the range, or on the global numpy state."""
    from ...utils import common_utils
    sub = cfg['GT_IGNORE_RANDOM']
    keep = float(sub['KEEP'])
    names_model = np.asarray(names_model)
    classes = np.array([class_names.index(n) + 1 if n in class_names else common_utils.IGNORE_CLASS_LABEL
                        for n in names_model], dtype=np.int32)
    target = names_model == sub['CLASS']
    if target.any():
        u = frame_rng(frame_id, 'GT_IGNORE_RANDOM').random(len(names_model))
        classes[target & (u >= keep)] = common_utils.IGNORE_CLASS_LABEL
    return classes, np.ones(len(names_model), dtype=np.float32)


def keep_length_mask(boxes, names_model, cfg):
    """GT_KEEP_LENGTH: True for every box that keeps its label, i.e. other classes and CLASS boxes with MIN <= dx < MAX."""
    sub = cfg['GT_KEEP_LENGTH']
    length = np.asarray(boxes, dtype=np.float64).reshape(-1, np.shape(boxes)[-1])[:, 3]
    return (np.asarray(names_model) != sub['CLASS']) | ((length >= float(sub['MIN'])) & (length < float(sub['MAX'])))


def model_names(names, map_dataset_to_model):
    """Dataset names (Waymo: Vehicle, Pedestrian, Cyclist, Sign) in the MODEL vocabulary, as prepare_data maps them."""
    names = np.asarray(names)
    if map_dataset_to_model is None:
        return names
    return np.array([map_dataset_to_model[n] for n in names]) if len(names) else names


def pitch_about(xyz, deg, pivot):
    """(n, 3) rotated about the lateral axis through `pivot`; deg > 0 raises the points ahead (+x)."""
    p = np.asarray(pivot, dtype=np.float64)
    out = pitch_xyz(np.asarray(xyz, dtype=np.float64) - p, deg) + p
    return out.astype(np.asarray(xyz).dtype)


def apply_points(points, cfg, frame_id):
    """The point half of PITCH_DEG and INTENSITY_MAP, on the stored cloud before SHIFT_COOR. Every other arm leaves
    points here."""
    arm = arm_of(cfg)
    if arm == 'INTENSITY_MAP':
        from ..intensity_swap import apply_points as map_intensity
        return map_intensity(points, cfg, frame_id)
    if arm != 'PITCH_DEG':
        return points
    out = np.array(points, copy=True)
    out[:, :3] = pitch_about(points[:, :3], pitch_of(cfg, frame_id), cfg['PIVOT'])
    return out


def apply_boxes(boxes, names_model, cfg, frame_id):
    """The box half of PITCH_DEG and GT_DIM_SCALE on (n, >= 7) boxes before SHIFT_COOR; only centres / dims change."""
    arm = arm_of(cfg)
    if arm == 'PITCH_DEG' and len(boxes):
        boxes = np.array(boxes, copy=True)
        boxes[:, :3] = pitch_about(boxes[:, :3], pitch_of(cfg, frame_id), cfg['PIVOT'])
    elif arm == 'GT_DIM_SCALE' and len(boxes):
        boxes = np.array(boxes, copy=True)
        names_model = np.asarray(names_model)
        for name, f in cfg['GT_DIM_SCALE'].items():
            m = names_model == name
            f = np.float32(f)
            boxes[m, 2] += (f - 1.0) * boxes[m, 5] / 2.0
            boxes[m, 3:6] *= f
    return boxes


def points_per_box(points, boxes):
    """Points of `points` inside each (n, >= 7) box, by pcdet's points_in_boxes_cpu (degenerate boxes count 0)."""
    counts = np.zeros(len(boxes), dtype=np.int64)
    if len(boxes) == 0 or len(points) == 0:
        return counts
    import torch
    from ...ops.roiaware_pool3d import roiaware_pool3d_utils
    valid = (np.asarray(boxes)[:, 3:6] > 1e-3).all(axis=1)
    if valid.any():
        pts = torch.from_numpy(np.ascontiguousarray(points[:, :3], dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(np.asarray(boxes)[valid, :7], dtype=np.float32))
        counts[valid] = roiaware_pool3d_utils.points_in_boxes_cpu(pts, b).numpy().sum(axis=1)
    return counts


def recount_emptied(stored, before, after):
    """The zero-point filter's count after an arm that removes points: the stored count, except 0 for a box the arm
    emptied (>= 1 point before, none after). With no stored count, the count after the arm."""
    after = np.asarray(after, dtype=np.int64)
    if stored is None:
        return after
    out = np.array(stored, dtype=np.int64, copy=True)
    out[(np.asarray(before) > 0) & (after == 0)] = 0
    return out


def reflection_keep(points, is_top, top_extrinsic, cfg, frame_id):
    """REFLECTION_DROP's keep mask over the stored cloud (before SHIFT_COOR): the TOP returns classified about the TOP's
    position (the extrinsic's translation, vehicle frame, z up), every other lidar's return kept."""
    from ..reflection_drop import keep_mask
    is_top = np.asarray(is_top, dtype=bool)
    assert len(is_top) == len(points), 'REFLECTION_DROP: TOP mask and cloud differ in length'
    origin = np.asarray(top_extrinsic, dtype=np.float64)[:3, 3]
    keep = np.ones(len(points), dtype=bool)
    keep[is_top] = keep_mask(np.asarray(points[is_top, :3], dtype=np.float64) - origin, points[is_top, 3],
                             cfg['REFLECTION_DROP'], frame_id)[0]
    return keep


def accumulated_top(points, is_top, cfg, sequence, sample_idx):
    """ACCUMULATED_TOP: the recorded cloud with its TOP points replaced by the frame's stored ones, as many as recorded (x, y, z; the other columns 0)."""
    sub = cfg['ACCUMULATED_TOP']
    new = np.load('%s/%s/%04d.npy' % (sub['DIR'], sequence, int(sample_idx)), mmap_mode='r')[ACCUMULATED_TOP_ARMS.index(sub['ARM'])]
    assert new.shape == (int(np.sum(is_top)), 3), 'ACCUMULATED_TOP: %s points stored for %d recorded TOP points' % (new.shape, np.sum(is_top))
    out = np.zeros((len(new), points.shape[1]), dtype=points.dtype)
    out[:, :3] = new * np.float32(ACCUMULATED_TOP_STEP)
    return np.concatenate([out, points[~np.asarray(is_top, dtype=bool)]])


def counts_after_redraw(recorded, redrawn, boxes):
    """(before, after) for recount_emptied when the cloud is drawn again: only the boxes that hold none of the new points are counted on
    the recorded cloud; elsewhere `before` is 1."""
    after = points_per_box(redrawn, boxes)
    before = np.ones(len(boxes), dtype=np.int64)
    empty = after == 0
    if empty.any():
        before[empty] = points_per_box(recorded, np.asarray(boxes)[empty])
    return before, after


def emptied_counts(points, keep, boxes):
    """(before, after) for recount_emptied when `keep` drops a few percent of the cloud, without counting the whole
    cloud twice: a box can be emptied only if it holds a dropped point, so only those boxes are counted on the full
    cloud. Exact for recount_emptied: before > 0 and after == 0 exactly where points_per_box would say so; elsewhere
    `before` / `after` are 1 / 1 (a box with no dropped point) or the true counts."""
    boxes = np.asarray(boxes)
    before = np.ones(len(boxes), dtype=np.int64)
    after = np.ones(len(boxes), dtype=np.int64)
    if len(boxes) == 0 or keep.all():
        return before, after
    lost = points_per_box(points[~keep], boxes)
    cand = lost > 0
    if cand.any():
        before[cand] = points_per_box(points, boxes[cand])
        after[cand] = before[cand] - lost[cand]
    return before, after


def finish(input_dict, cfg, class_names, map_dataset_to_model, frame_id):
    """The arms that need the frame's points and boxes together (after SHIFT_COOR), on __getitem__'s input_dict:
    REGION_THIN (with the differential recount), REFLECTION_DROP (its mask from reflection_keep, with the same recount)
    GT_IGNORE_BY_RANGE / GT_IGNORE_RANDOM (gt_classes / gt_scores from model names), GT_KEEP_LENGTH (boxes removed) and
    ACCUMULATED_TOP (the recount alone; the cloud was replaced when it was read)."""
    arm = arm_of(cfg)
    boxes = input_dict.get('gt_boxes', None)
    if arm == 'REFLECTION_DROP':
        keep = input_dict.pop('reflection_keep')
        assert boxes is not None, 'REFLECTION_DROP is for labelled training frames'
        before, after = emptied_counts(input_dict['points'], keep, boxes)
        input_dict['points'] = input_dict['points'][keep]
        input_dict['num_points_in_gt'] = recount_emptied(input_dict.get('num_points_in_gt', None), before, after)
        return input_dict
    if arm == 'ACCUMULATED_TOP':
        recorded = input_dict.pop('recorded_points')
        assert boxes is not None, 'ACCUMULATED_TOP is for labelled training frames'
        before, after = counts_after_redraw(recorded, input_dict['points'], boxes)
        input_dict['num_points_in_gt'] = recount_emptied(input_dict.get('num_points_in_gt', None), before, after)
        return input_dict
    if boxes is None:
        return input_dict
    if arm == 'REGION_THIN' and cfg['REGION_THIN']['SIDE'] == 'background' and float(cfg['BOX_MARGIN']) >= 0:
        # Background thinning keeps every point inside the enlarged boxes, which contain the boxes: no box can be
        # emptied, so the stored count stands and the two counting passes are skipped.
        input_dict['points'] = region_thin(input_dict['points'], boxes, frame_id, cfg)
    elif arm == 'REGION_THIN':
        before = points_per_box(input_dict['points'], boxes)
        input_dict['points'] = region_thin(input_dict['points'], boxes, frame_id, cfg)
        after = points_per_box(input_dict['points'], boxes)
        input_dict['num_points_in_gt'] = recount_emptied(input_dict.get('num_points_in_gt', None), before, after)
    elif arm == 'GT_IGNORE_BY_RANGE':
        names = model_names(input_dict['gt_names'], map_dataset_to_model)
        input_dict['gt_classes'], input_dict['gt_scores'] = ignore_labels(boxes, names, list(class_names), cfg,
                                                                          frame_id)
    elif arm == 'GT_IGNORE_RANDOM':
        names = model_names(input_dict['gt_names'], map_dataset_to_model)
        input_dict['gt_classes'], input_dict['gt_scores'] = random_ignore_labels(names, list(class_names), cfg,
                                                                                 frame_id)
    elif arm == 'GT_KEEP_LENGTH' and len(boxes):
        m = keep_length_mask(boxes, model_names(input_dict['gt_names'], map_dataset_to_model), cfg)
        for k in ('gt_names', 'gt_boxes', 'num_points_in_gt'):
            if input_dict.get(k, None) is not None:
                assert len(input_dict[k]) == len(m), 'GT_KEEP_LENGTH: %s and the boxes differ in length' % k
                input_dict[k] = np.asarray(input_dict[k])[m]
    return input_dict
