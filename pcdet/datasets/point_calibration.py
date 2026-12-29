"""Measure the radial point-density histograms the density correction needs, at load time.

`sample_points_hist_based` compares a source histogram against a target one and drops source points
until the two match. Those histograms were shipped as `hist_dist_<dataset>_<tag>.npy`, which caused
three problems:

  * they are RAW COUNTS over however many frames that analysis run happened to process (1,020-1,160
    for the files in use), so the target/source ratio silently inherits any frame-count difference;
  * their shape disagrees with a direct measurement of the same data by up to 1.8x per bin;
  * they go stale the moment anything upstream changes - a different MAX_SWEEPS, a platform subset,
    a different POINT_CLOUD_RANGE - with nothing to detect that they have.

Measuring them from the datasets actually being trained on removes all three, and is normalised
per frame by construction.

It runs ONCE per training run, before the dataloaders are first iterated, so the default sample of
1000 frames per domain is affordable against a multi-hour job. There is no incremental or
per-epoch update: a histogram measured mid-training would not reach the forked DataLoader workers
anyway (see 20260921_02).

See experiments_md/20260922_02_dataset_and_platform_domain_gap_analysis.md, defect 3.
"""
from contextlib import ExitStack

import numpy as np

from .processor.data_processor import DataProcessor

# Defaults for the three knobs. Bin RESOLUTION is MAX_DIST / DEFAULT_BINS - 1.5 m as shipped -
# and both halves are configurable: HIST_DIST_MAX_DIST and HIST_DIST_BINS. The extent must cover
# POINT_CLOUD_RANGE, since everything beyond it is clipped into the last bin rather than dropped,
# which would quietly merge the whole far field into one rate.
MAX_DIST = 75.0
DEFAULT_BINS = 50
DEFAULT_FRAMES = 1000


def cone_mask(points, fov_degree, heading_degree=0.0):
    """Points whose azimuth lies within `fov_degree` (FULL angle) of `heading_degree` (0 = +x)."""
    az = np.degrees(np.arctan2(points[:, 1], points[:, 0])) - heading_degree
    az = (az + 180.0) % 360.0 - 180.0
    return np.abs(az) <= fov_degree / 2.0


def points_in_grid(points, pc_range):
    """Points the voxel generator takes: inside [min, max) of POINT_CLOUD_RANGE on x, y AND z.

    The processor's range mask (`mask_points_by_range`) cuts x and y only, so `dataset[i]['points']` still holds the
    returns above and below the voxel grid. On nuScenes they are about two thirds of the points beyond 50 m (upward
    beams on buildings and trees), so a histogram over every return matches a source to the target on points the
    detector never sees (experiments_md 20261003_05 §5 item 28).
    """
    lo, hi = np.asarray(pc_range[:3]), np.asarray(pc_range[3:6])
    return points[np.all((points[:, :3] >= lo) & (points[:, :3] < hi), axis=1)]


def compute_range_histogram(dataset, num_frames=DEFAULT_FRAMES, num_bins=DEFAULT_BINS,
                            max_dist=MAX_DIST, logger=None, fov_degree=None, fov_heading=0.0, pc_range=None):
    """Mean points per frame per radial bin, measured through the dataset's own pipeline.

    Sampling goes through `dataset[i]`, so the points counted are exactly the ones the correction
    will later see: range-masked, in the dataset's own coordinate frame, after whatever loader
    transforms that dataset applies. The correction itself no-ops while either histogram is None,
    which is the state during this call, so the measurement is not circular.

    Frames are taken on a stride rather than at random so the estimate is deterministic - two runs
    of the same config produce the same histogram.

    `fov_degree` counts only points inside that azimuth cone (FULL angle, centred on
    `fov_heading`). Needed whenever one side of the pair covers a narrower field of view than the
    other: a radial histogram pooled over azimuth compares a cone-limited sensor against the whole
    360 degrees of the other, which is a comparison of totals, not of density. PandarGT puts 99% of
    its points inside +-30 deg, so pooled it reads 0.60x Pandar64 per frame while inside its own
    cone it is 4.0x DENSER - the pooled pair gets even the DIRECTION of the correction wrong
    (experiments_md/20260928_02). Both sides must be measured in the same cone; the rate is then
    applied to every source point by radius, which assumes the source's density does not depend on
    azimuth - true of a spinning sensor, and moot for a flash one whose points are all in the cone.

    `pc_range` (DATA_CONFIG.HIST_DIST_IN_GRID) counts only the points inside the voxel grid, z included - see
    points_in_grid. None counts every point the loader returns, as every config before 2026-11-03.
    """
    n = len(dataset)
    if n == 0:
        raise ValueError('cannot measure a histogram from an empty dataset')
    step = max(1, n // num_frames)
    edges = np.linspace(0, max_dist, num_bins + 1)
    total = np.zeros(num_bins, dtype=np.float64)
    used = 0
    for idx in range(0, n, step):
        if used >= num_frames:
            break
        points = dataset[idx].get('points', None)
        if points is None or not len(points):
            continue
        if fov_degree is not None:
            points = points[cone_mask(points, fov_degree, fov_heading)]
        if pc_range is not None:
            points = points_in_grid(points, pc_range)
        dist = np.linalg.norm(points[:, 0:2], axis=1)
        total += np.histogram(np.clip(dist, 0, max_dist - 1e-4), bins=edges)[0]
        used += 1
    if used == 0:
        raise ValueError('no usable frames while measuring a histogram')
    hist = total / used
    if logger is not None:
        logger.info('point calibration: measured %s over %d frames, %.0f pts/frame in range%s%s'
                    % (getattr(dataset, 'dataset_ontology', '?'), used, hist.sum(),
                       '' if fov_degree is None
                       else ' inside the %g deg cone at heading %g' % (fov_degree, fov_heading),
                       '' if pc_range is None else ' inside the voxel grid (z included)'))
    return hist


def calibration_target_config(target_cfg, split=None):
    """The target dataset config to MEASURE the calibration target on, as a copy.

    The calibration target is built in eval mode (no augmentation, no labels read), and eval mode
    reads the config's 'test' split - which for every target here is the EVALUATION set (nuScenes
    val, KITTI val, PandaSet val). No label is used, but measuring on the frames that are later
    scored makes the procedure transductive. `split='train'` points the eval-mode view at the
    target's TRAIN split instead - inductive UDA - by copying DATA_SPLIT/INFO_PATH 'train' into
    'test' on a deep copy; the original config is untouched.

    `split` defaults to `target_cfg.HIST_DIST_TARGET_SPLIT`, else 'train' since 2026-09-30. Before
    that date every train.py calibration read 'test'. Measured impact (experiments_md/20260930_02),
    as the median / p90 per-bin rate change against a same-split noise floor: nuScenes 3.8% / 8.5%
    (noise 2.6% / 7.5%), PandarGT in-cone 4.1% / 11% (noise 2.6% / 8.0%), KITTI 8.4% / 25% (noise
    2.9% / 7.4%) - KITTI's train and val drives differ beyond sampling noise. Set 'test' to reproduce
    a pre-2026-09-30 row exactly.
    """
    import copy
    split = split or target_cfg.get('HIST_DIST_TARGET_SPLIT', 'train')
    if split not in ('train', 'test'):
        raise ValueError("HIST_DIST_TARGET_SPLIT must be 'train' or 'test', got %r" % (split,))
    cfg = copy.deepcopy(target_cfg)
    if split == 'train':
        for key in ('DATA_SPLIT', 'INFO_PATH'):
            if key in cfg and 'train' in cfg[key]:
                cfg[key]['test'] = cfg[key]['train']
    return cfg, split


def source_data_config(cfg, block=None):
    """The one source block of a resolved config: DATA_CONFIG, or the only entry of DATA_CONFIGS (the multi-source form the
    Lyft-40 rows use, e.g. DATA_CONFIGS.LYFT_40BEAM). A config with several sources has no single source view, so that
    asserts (experiments_md 20261003_05 §5 item 37b), unless `block` names the DATA_CONFIGS entry to take (item 127: a
    two-platform Lyft row matched platform by platform)."""
    if block is not None:
        blocks = cfg.get('DATA_CONFIGS', None) or {}
        assert block in blocks, 'block %s is not a DATA_CONFIGS entry (entries: %s)' % (block, list(blocks))
        return blocks[block]
    if 'DATA_CONFIG' in cfg:
        return cfg.DATA_CONFIG
    blocks = list((cfg.get('DATA_CONFIGS', None) or {}).values())
    assert len(blocks) == 1, 'expected DATA_CONFIG or exactly one DATA_CONFIGS entry, got %d' % len(blocks)
    return blocks[0]


def build_reference_source(cfg_file, logger=None, block=None):
    """The SOURCE dataset of `cfg_file` (its source block, see source_data_config; CLASS_NAMES and ONTOLOGY), in training
    mode, as that row trains. `block` names the DATA_CONFIGS entry of a multi-source config.

    Only `dataset[i]` is read, so no loader is iterated. Run from tools/, where config paths resolve.
    """
    from easydict import EasyDict

    from ..config import cfg_from_yaml_file
    from . import build_dataloader
    ref = EasyDict()
    cfg_from_yaml_file(cfg_file, ref)
    dataset, _, _ = build_dataloader(dataset_cfg=source_data_config(ref, block), class_names=ref.CLASS_NAMES, batch_size=1,
                                     dist=False, workers=0, logger=logger, training=True,
                                     model_ontology=ref.get('ONTOLOGY', None))
    return dataset


def calibration_reference(data_config, source_set, calib_target, logger=None, build_reference=build_reference_source):
    """What one source's density calibration is matched to, and the range its histograms count: (dataset, pc_range).

    Default: `calib_target` (the target's eval-mode view, calibration_target_config) and every point the loader returns,
    as every config before 2026-11-03.

    DATA_CONFIG.HIST_DIST_REFERENCE_CFG names a config whose SOURCE dataset, in training mode, replaces the target view:
    the source is thinned to that training arm's per-bin counts instead of the target's. It exists for a count-matched
    control - the P->N density twin calibrated to the scan-lattice arm (experiments_md 20261003_05 §5 item 29) - and needs
    the same POINT_CLOUD_RANGE as this source. DATA_CONFIG.HIST_DIST_IN_GRID: True counts both sides inside the voxel
    grid, z included (points_in_grid). train.py and tools/analysis/arm_point_count_bins.py both take the pair from here.
    DATA_CONFIG.HIST_DIST_REFERENCE_BLOCK (opt-in, item 127) names the DATA_CONFIGS entry of a multi-source reference config,
    so each platform of a two-platform row is matched to the same platform of the reference row.
    """
    reference = calib_target
    ref_cfg = data_config.get('HIST_DIST_REFERENCE_CFG', None)
    ref_block = data_config.get('HIST_DIST_REFERENCE_BLOCK', None)
    assert ref_block is None or ref_cfg, 'HIST_DIST_REFERENCE_BLOCK needs HIST_DIST_REFERENCE_CFG'
    if ref_cfg:
        reference = build_reference(ref_cfg, logger=logger, **({'block': ref_block} if ref_block else {}))
        assert np.allclose(reference.point_cloud_range, source_set.point_cloud_range), \
            ('HIST_DIST_REFERENCE_CFG %s has POINT_CLOUD_RANGE %s, this source %s'
             % (ref_cfg, list(reference.point_cloud_range), list(source_set.point_cloud_range)))
        if logger is not None:
            logger.info('point calibration: matched to the SOURCE of %s%s (training mode), not to the target'
                        % (ref_cfg, ' [%s]' % ref_block if ref_block else ''))
    pc_range = source_set.point_cloud_range if data_config.get('HIST_DIST_IN_GRID', False) else None
    return reference, pc_range


class _augmentation_off:
    """Measure a dataset with its training augmentation switched off, restoring it afterwards.

    A cone-restricted histogram assumes the sensor's own orientation: the cone is fixed at
    `fov_heading`. A SOURCE dataset is sampled in training mode, so random world flips and rotations
    turn a limited-FOV source (PandarGT, all points within +-30 deg) away from that heading before
    the cone is applied. Job 27001 (flash -> spin) counted 18,802 flash points per frame in the cone
    against the ~59k really there, so its source looked SPARSER than the spin target and the
    thinning it existed to test was a no-op in 40 of 50 bins (experiments_md/20261001_03 section 5c).
    Radial rates are applied by radius, which rotation does not change, so measuring unrotated and
    applying to rotated points is consistent. Emptying the augmentor's queue (rather than flipping
    `training`) leaves every other part of the training-mode pipeline as it is.
    """

    def __init__(self, dataset):
        base = dataset if hasattr(dataset, 'data_augmentor') else getattr(dataset, 'dataset', dataset)
        self.augmentor = getattr(base, 'data_augmentor', None)

    def __enter__(self):
        if self.augmentor is not None:
            self.saved, self.augmentor.data_augmentor_queue = self.augmentor.data_augmentor_queue, []
        return self

    def __exit__(self, *exc):
        if self.augmentor is not None:
            self.augmentor.data_augmentor_queue = self.saved
        return False


class _point_budget_off:
    """Measure a dataset with its fixed point budget (`sample_points`) switched off, restoring it afterwards.

    A point-based detector (IA-SSD) samples every frame to a FIXED count (16,384) in its processor, and
    `compute_range_histogram` measures through `dataset[i]`, i.e. after that step. With the budget on, both sides
    read 16,384 points per frame: the correction would compare two clouds the budget has already equalised, reshape
    only the radial profile, and leave the source BELOW the budget, so the budget would then pad it with duplicates.
    The correction runs BEFORE the budget in the processor list, so the cloud it has to match is the target as its
    sensor delivers it: measure both sides with the budget removed (DATA_CONFIG.HIST_DIST_BEFORE_POINT_BUDGET; the
    IA-SSD replication of the Waymo -> nuScenes attribution control, experiments_md 20261005_01 §15.8). Only
    `sample_points` entries leave the queue; every other step, the correction's own no-op included, stays.
    """

    def __init__(self, dataset):
        base = dataset if hasattr(dataset, 'data_processor') else getattr(dataset, 'dataset', dataset)
        self.processor = getattr(base, 'data_processor', None)

    def __enter__(self):
        if self.processor is not None:
            self.saved = self.processor.data_processor_queue
            self.processor.data_processor_queue = [
                p for p in self.saved if getattr(getattr(p, 'func', None), '__name__', '') != 'sample_points']
        return self

    def __exit__(self, *exc):
        if self.processor is not None:
            self.processor.data_processor_queue = self.saved
        return False


def point_budget_after_correction(processor_cfgs):
    """True when a fixed point budget (`sample_points`) is listed AFTER `sample_points_hist_based`.

    Such a config must measure its histograms with the budget removed (HIST_DIST_BEFORE_POINT_BUDGET); train.py
    refuses it otherwise, because the measurement would then read the budget, not the sensors (_point_budget_off).
    """
    names = [p.get('NAME') for p in (processor_cfgs or [])]
    if 'sample_points_hist_based' not in names:
        return False
    return 'sample_points' in names[names.index('sample_points_hist_based') + 1:]


def link_point_calibration(source_set, target_set, num_frames=DEFAULT_FRAMES,
                           num_bins=DEFAULT_BINS, max_dist=MAX_DIST, logger=None,
                           fov_degree=None, fov_heading=0.0, skip_point_budget=False, pc_range=None):
    """Measure both domains and install the pair into the SOURCE dataset's processor.

    Only the source is corrected: the target's own calibration target is itself, which makes its
    rate identically 1. Installing on the source alone keeps that explicit.

    Must run before the dataloaders are first iterated, since DataLoader workers fork a copy of the
    dataset and never see later mutations - the same hazard as
    experiments_md/20260921_02_persistent_workers_stale_dataset_state.md.

    `fov_degree`/`fov_heading` (DATA_CONFIG.HIST_DIST_FOV_DEGREE / _HEADING) measure BOTH sides
    inside one azimuth cone - see compute_range_histogram. None keeps the pooled 360-degree
    measurement every existing config uses.

    `skip_point_budget` (DATA_CONFIG.HIST_DIST_BEFORE_POINT_BUDGET) measures BOTH sides with their fixed
    `sample_points` budget removed - see _point_budget_off. False keeps every existing config's measurement.

    `pc_range` (DATA_CONFIG.HIST_DIST_IN_GRID, via calibration_reference) counts BOTH sides inside the voxel grid only.
    The rate is still applied to every source point by radius; points outside the grid never reach the detector.
    """
    # With a cone, measure the source unrotated (see _augmentation_off); without one, exactly as before.
    with ExitStack() as stack:
        if fov_degree is not None:
            stack.enter_context(_augmentation_off(source_set))
        if skip_point_budget:
            stack.enter_context(_point_budget_off(source_set))
        src = compute_range_histogram(source_set, num_frames, num_bins, max_dist, logger=logger,
                                      fov_degree=fov_degree, fov_heading=fov_heading, pc_range=pc_range)
    with ExitStack() as stack:
        if skip_point_budget:
            stack.enter_context(_point_budget_off(target_set))
        tgt = compute_range_histogram(target_set, num_frames, num_bins, max_dist, logger=logger,
                                      fov_degree=fov_degree, fov_heading=fov_heading, pc_range=pc_range)
    source_set.data_processor.set_hist_dist(src, tgt, max_dist=max_dist)
    if logger is not None:
        rate = source_set.data_processor.per_bin_sample_rate()
        guarded = int((src <= 0.01 * src.mean()).sum())
        logger.info('point calibration: sample rate %.2f..%.2f, below 1 in %d of %d bins, '
                    '%d bin(s) left uncorrected as under-populated'
                    % (rate.min(), rate.max(), int((rate < 1).sum()), num_bins, guarded))
        if (rate >= 1).all():
            logger.warning('point calibration: rate >= 1 in every bin - the correction is a no-op. '
                           'The source is sparser than the target everywhere; accumulate sweeps '
                           'instead (MAX_SWEEPS).')
    return src, tgt


def compute_foreground_histograms(dataset, num_frames=DEFAULT_FRAMES, num_bins=DEFAULT_BINS,
                                  max_dist=MAX_DIST, logger=None, label='', min_points_in_box=1,
                                  class_ids=None, indices=None):
    """Mean points per frame per radial bin, split into inside-box and outside-box channels.

    Boxes come from `dataset[idx]['gt_boxes']`, which is real annotation for a source domain and
    PSEUDO-LABELS for a self-training target - the target dataset fills them from `PSEUDO_LABELS`
    in train mode. That is the whole point: it makes a foreground-aware correction computable
    without target annotation, and so UDA-legal. It also means this must run AFTER the first
    pseudo-label generation pass, or the target's boxes do not exist yet.

    Ignored pseudo-labels (negative class index, the ones memory voting has demoted) are excluded,
    so the target foreground channel counts only boxes the teacher currently stands behind.

    A box containing NO POINTS is excluded from the per-box denominator (`min_points_in_box`).
    It contributes nothing to the numerator by definition, so counting it can only drag the mean
    down, and what it measures is not density: an empty box records annotation policy, occlusion or
    sensor coverage. PandarGT makes the size of that plain - it labels the full 360 degrees while
    seeing about +-30, so 80.2% of its Car boxes are empty, and including them would put the
    foreground estimate a factor of five below the density any detector actually sees. This is the
    same confound as counting foreground per FRAME, one level down.

    The foreground channel is POINTS PER BOX; the background channel is points per frame. That
    asymmetry is deliberate and load-bearing. Foreground points per *frame* conflates how densely
    each object is sampled - the only thing the correction can act on - with how many objects the
    dataset happens to label, and those differ enormously: 22.0 Car/frame on Lyft against 4.31 on
    KITTI, and KITTI annotates 0% of its boxes behind the vehicle (camera FOV only) where the
    360-degree sets annotate ~40%. Comparing per-frame totals across that gap cuts Lyft foreground
    by 63% purely for labelling more cars. Per box, the number of boxes cancels and what is left is
    sampling density, which is what a detector sees per object.

    `class_ids` (1-based indices into the dataset's class_names) restricts the foreground channel
    to those classes; points inside boxes of any other class are counted as BACKGROUND, which is
    how `sample_points_hist_based` will treat them. None pools every class.

    `indices` restricts the sample to those dataset positions - the loader's Subset indices. The
    loader wraps a Subset, and under --use_subset that is 16 frames while `len(dataset)` is the
    whole split: striding over the whole split then asks the pseudo-labelled target for frames the
    16-frame generation pass never labelled (job 26406). None means every position, the normal case
    where the Subset is the identity.

    Returns (foreground per box, background per frame, total per frame).
    """
    positions = list(range(len(dataset))) if indices is None else list(indices)
    n = len(positions)
    if n == 0:
        raise ValueError('cannot measure a histogram from an empty dataset')
    step = max(1, n // num_frames)
    edges = np.linspace(0, max_dist, num_bins + 1)
    fg = np.zeros(num_bins, dtype=np.float64)
    bg = np.zeros(num_bins, dtype=np.float64)
    nbox = np.zeros(num_bins, dtype=np.float64)
    total = np.zeros(num_bins, dtype=np.float64)
    used, with_boxes, empty_boxes, seen_boxes = 0, 0, 0, 0
    for idx in positions[::step]:
        if used >= num_frames:
            break
        data_dict = dataset[idx]
        points = data_dict.get('points', None)
        if points is None or not len(points):
            continue
        boxes = data_dict.get('gt_boxes', None)
        if boxes is not None and len(boxes):
            boxes = np.asarray(boxes)
            if boxes.shape[1] > 7:                       # drop ignored pseudo-labels
                boxes = boxes[boxes[:, 7] > 0]
            boxes = DataProcessor.foreground_boxes(boxes, class_ids)
            with_boxes += 1 if len(boxes) else 0
        mask, per_box, kept = dataset.data_processor.box_occupancy(points, boxes)
        dist = np.clip(np.linalg.norm(points[:, 0:2], axis=1), 0, max_dist - 1e-4)
        fg += np.histogram(dist[mask], bins=edges)[0]
        bg += np.histogram(dist[~mask], bins=edges)[0]
        total += np.histogram(dist, bins=edges)[0]
        if len(kept):
            # `kept` rather than `boxes`: degenerate boxes were dropped before counting, so using
            # the original array here would put boxes in the denominator that contributed no
            # points to the numerator - the very error this exclusion exists to remove.
            occupied = kept[per_box >= min_points_in_box]
            seen_boxes += len(kept)
            empty_boxes += len(kept) - len(occupied)
            if len(occupied):
                bdist = np.clip(np.linalg.norm(occupied[:, 0:2], axis=1), 0, max_dist - 1e-4)
                nbox += np.histogram(bdist, bins=edges)[0]
        used += 1
    if used == 0:
        raise ValueError('no usable frames while measuring a histogram')
    fg_per_frame = fg.sum() / used
    # points PER BOX, so the boxes-per-frame difference between datasets cancels; bins with no
    # boxes stay 0 and the rate guard leaves them uncorrected
    fg = np.divide(fg, nbox, out=np.zeros_like(fg), where=nbox > 0)
    bg, total = bg / used, total / used
    if logger is not None:
        share = fg_per_frame / max(total.sum(), 1e-9)
        logger.info('point calibration [%s]: %d frames (%d with boxes), %.1f boxes/frame, '
                    '%.0f pts/box peak, %.0f bg pts/frame, foreground share %.2f%%'
                    % (label, used, with_boxes, nbox.sum() / used, fg.max(), bg.sum(),
                       100 * share))
        if seen_boxes:
            logger.info('point calibration [%s]: %d of %d boxes held fewer than %d points and are '
                        'excluded from the per-box mean (%.1f%%)'
                        % (label, empty_boxes, seen_boxes, min_points_in_box,
                           100.0 * empty_boxes / seen_boxes))
            if empty_boxes == seen_boxes:
                logger.warning(
                    'point calibration [%s]: EVERY box was empty, so the foreground channel has no '
                    'denominator and its rate will be 1 everywhere. For a flash or forward-facing '
                    'sensor check the FOV; for a self-training target check that pseudo-labels '
                    'exist and are not all ignored.' % label)
        if with_boxes == 0:
            # Report the counters, not just the conclusion. Job 25941 hit this on its SOURCE - a
            # labelled Lyft domain that demonstrably HAS boxes when the same call is made on a
            # freshly built dataset (58 kept, fg.sum() 17,031), so the cause is the dataset's state
            # at call time and the message as written gave nothing to go on. `n` and `step` say
            # whether the wrong object was passed; `used` separates "no frames" from "no boxes".
            logger.warning('point calibration [%s]: NO boxes in any sampled frame - the foreground '
                           'channel is empty and its rate will be 1 everywhere, so the correction '
                           'degenerates to the uniform one. Diagnostics: len(dataset)=%d, '
                           'stride=%d, frames_used=%d, frames_with_boxes=0, boxes_seen=%d, '
                           'dataset=%s, training=%s. For a self-training TARGET this means '
                           'pseudo-labels had not been generated yet; for a labelled SOURCE it '
                           'means gt_boxes were absent or empty at call time, which is a bug.'
                           % (label, n, step, used, seen_boxes,
                              type(dataset).__name__, getattr(dataset, 'training', '?')))
    return fg, bg, total


def link_foreground_calibration(source_set, target_set, num_frames=DEFAULT_FRAMES,
                                num_bins=DEFAULT_BINS, max_dist=MAX_DIST, logger=None,
                                source_hist=None, min_points_in_box=1, class_ids=None,
                                source_indices=None, target_indices=None):
    """Foreground-aware calibration: correct inside-box and outside-box points separately.

    A single per-bin rate cannot change a bin's foreground SHARE - it scales the points on objects
    and the points on everything else by the same factor - so matching the global radial profile
    leaves source objects at exactly sigma_src/sigma_tgt of the target's object density, measured
    at 0.42-0.76x across the source datasets. Splitting the correction into two channels,
    `min(F_t/F_s, 1)` inside boxes and `min(B_t/B_s, 1)` outside, gives it the degree of freedom it
    structurally lacked, and derives the direction per bin from data rather than assuming one.

    Replaces `link_point_calibration` rather than supplementing it: the whole-cloud pair is
    installed too, as the exact sum of the two channels, because the correction needs it for the
    bin count and for the no-op guard.

    Called again after each pseudo-label update, since the labels define the target foreground
    channel and the two have to move together. Pass the source pair back in as `source_hist` on
    every call after the first - see the note in the body for why that is required, not merely
    faster.

    Ordering is load-bearing twice over. The measurement must precede any installation, or the
    source would be measured through a correction that is already running - the histograms are
    taken while every rate is still absent, so the measurement is not circular. And it must precede
    the first iteration of any loader over either dataset, since workers fork a copy.
    """
    if source_hist is None:
        fg_s, bg_s, tot_s = compute_foreground_histograms(
            source_set, num_frames, num_bins, max_dist, logger=logger, label='source',
            min_points_in_box=min_points_in_box, class_ids=class_ids, indices=source_indices)
    else:
        # Re-measuring the source on a refresh would read points the correction installed last time
        # has ALREADY thinned, compounding the rate on every pass. The source distribution does not
        # change anyway, so it is measured once and passed back in.
        fg_s, bg_s, tot_s = source_hist
    fg_t, bg_t, tot_t = compute_foreground_histograms(
        target_set, num_frames, num_bins, max_dist, logger=logger,
        label='target (pseudo-labels)', min_points_in_box=min_points_in_box, class_ids=class_ids,
        indices=target_indices)
    # The whole-cloud pair is the per-FRAME total. It cannot be fg + bg any more: fg is per box.
    source_set.data_processor.set_hist_dist(tot_s, tot_t, max_dist=max_dist)
    source_set.data_processor.set_foreground_hist(fg_s, bg_s, fg_t, bg_t, class_ids=class_ids)
    if logger is not None:
        proc = source_set.data_processor
        r_fg, r_bg = proc.per_bin_sample_rate(None, 'fg'), proc.per_bin_sample_rate(None, 'bg')
        live = (fg_s > 0) & (fg_t > 0)
        dens = (fg_t[live].sum() / max(fg_s[live].sum(), 1e-9)) if live.any() else float('nan')
        logger.info('point calibration: foreground-aware (fg classes %s). fg rate %.2f..%.2f, '
                    'bg rate %.2f..%.2f'
                    % ('all' if class_ids is None else list(class_ids),
                       r_fg.min(), r_fg.max(), r_bg.min(), r_bg.max()))
        logger.info('point calibration: points per box tgt/src = %.2f - below 1 means source '
                    'objects are over-sampled and the foreground channel will thin them; above 1 '
                    'means the uniform correction would have starved them' % dens)
        logger.warning('point calibration: the target foreground channel is measured from '
                       'PSEUDO-LABELS, so any teacher recall below 1 UNDER-estimates it and biases '
                       'the foreground rate DOWNWARD - the same direction as the defect this is '
                       'meant to fix. Generate pseudo-labels at a high-recall SCORE_THRESH.')
    # The SOURCE triple is returned in exactly the form `source_hist` takes back, so a caller can do
    # `src_hist, _ = link_foreground_calibration(...)` on the first pass and pass `source_hist=src_hist`
    # on every later one. It used to return the pair (fg, bg) while expecting the triple back: the
    # second pass raised `not enough values to unpack` - never seen before 2026-09-30 because no row
    # had ever regenerated pseudo-labels twice (frozen teacher, single pass). Job 26706.
    return (fg_s, bg_s, tot_s), (fg_t, bg_t, tot_t)
