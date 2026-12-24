"""Checks before the equal-count control for accumulation (EQ) reaches a GPU (experiments_md 20261003_05 §5 item 143,
analysis 2; bug-prevention checklist rules 3, 4 and 8). CPU, ANALYSIS. Run from tools/ as a Slurm CPU job.

    python analysis/item143_eq_checks.py identity <identity cfg> <ACC cfg> <block> <n> <out.json>
        EQ at its identity setting (count reference = ACC's own config): the calibration is measured as train.py measures
        it, with np.random / random seeded 1000 + index inside every __getitem__, so the two histograms must be EQUAL and
        the keep probability 1 in every bin; then every training sample (all keys, arrays exactly, dtype included) must
        equal ACC's on n strided frames under the same seeds. Exit 1 otherwise.
    python analysis/item143_eq_checks.py refcheck <reference cfg> <S cfg> <block> <n> <out.json>
        The count reference's platform block (ACC's config at MAX_SWEEPS 1) against S's loader (one DATA_CONFIG at
        MAX_SWEEPS 1) on the same frames (matched by lidar_path), same seeds: every key equal. Exit 1 otherwise.
    python analysis/item143_eq_checks.py boxes <EQ cfg> <block> <n> <out.json>
        EQ calibrated as train.py calibrates it (seed 0 before the measurement); the keep probability per 1.5-m bin and
        the calibration check (below 1 in every bin both sides populate); per class, the positive boxes entering
        drop_empty_gt_boxes that held points before the thinning and none after (the boxes the thinning empties, which
        the drop removes); points per Car box before / after the thinning; points per frame kept; and CenterHead's
        assigned targets on batches of 3 processed frames (positive boxes against heatmap peaks per class). Exit 1 if the
        calibration check fails or Car peaks differ from Car positive boxes by more than 2 %.
    python analysis/item143_eq_checks.py gate <EQ measure.json> <reference measure.json> <out.json>
        From analysis/arm_point_count_bins.py measure outputs of the same platform block (same frames): EQ's in-grid points
        per 5-m bin within [0.90, 1.10] of S's (the reference block) in every 0-70-m bin holding >= 1 % of S's 0-70-m
        points. Exit 1 otherwise.

analysis/emptied_boxes.py is not used: it neither installs the on-the-fly histograms (so the thinning would be a no-op)
nor sees boxes that drop_empty_gt_boxes has already removed; `boxes` counts the same quantity with both in place.
"""
import json
import random
import sys

import numpy as np

GATE_BAND = (0.90, 1.10)
GATE_MAX = 70.0
GATE_MIN_SHARE = 0.01
PEAK_TOL = 0.02


# ---------------------------------------------------------------- pure helpers (tested in tests/test_item143_eq_configs.py)

def arrays_equal(a, b):
    """Exact equality of two arrays, dtype and shape included; NaN equals NaN for floating dtypes."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.floating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def compare_samples(d1, d2):
    """Keys that differ between two training samples: missing on one side, unequal arrays, or unequal repr otherwise."""
    bad = sorted(set(d1) ^ set(d2))
    for k in sorted(set(d1) & set(d2)):
        v1, v2 = d1[k], d2[k]
        if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
            if not arrays_equal(v1, v2):
                bad.append(k)
        elif repr(v1) != repr(v2):
            bad.append(k)
    return bad


def calibration_check(src, tgt, rate, min_share=0.001):
    """The keep probability is below 1 in every bin holding >= min_share of the SOURCE's points: no populated source bin is
    left whole. (Until 2026-12-21 15:48 it read only bins that both sides populated above 1 % of their mean bin, the
    processor's guard, so it passed the 0-1.5-m bin that the guard left whole; CPU job 41631's gate caught it.)"""
    src, tgt, rate = (np.asarray(x, dtype=np.float64) for x in (src, tgt, rate))
    populated = src / max(src.sum(), 1e-12) >= min_share
    at_one = [int(i) for i in np.flatnonzero(populated & (rate >= 1.0))]
    kept_whole = float(src[rate >= 1.0].sum() / max(src.sum(), 1e-12))
    return dict(populated=int(populated.sum()), populated_at_or_above_1=at_one, source_share_kept_whole=kept_whole,
                passed=bool(populated.any() and not at_one))


def gate_reading(eq_mean, ref_mean, edges):
    """EQ / reference in-grid points per 5-m bin over 0-70 m, read in the bins holding >= 1 % of the reference's points."""
    edges = np.asarray(edges, dtype=np.float64)
    k = int(np.sum(edges[1:] <= GATE_MAX + 1e-9))
    e, r = np.asarray(eq_mean[:k], dtype=np.float64), np.asarray(ref_mean[:k], dtype=np.float64)
    counted = r / r.sum() >= GATE_MIN_SHARE
    ratio = np.where(r > 0, e / np.maximum(r, 1e-12), np.inf)
    outside = [int(i) for i in np.flatnonzero(counted & ((ratio < GATE_BAND[0]) | (ratio > GATE_BAND[1])))]
    return dict(ratio=[float(x) for x in ratio], counted=[int(i) for i in np.flatnonzero(counted)],
                frame_ratio=float(e.sum() / r.sum()), bins_outside=outside, passed=not outside)


def strided(n_total, n):
    return list(range(0, n_total, max(1, n_total // n)))[:n]


# ---------------------------------------------------------------- dataset plumbing

def _setup():
    sys.path.insert(0, '.')
    import _init_path  # noqa: F401


def load_cfg(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    return cfg_from_yaml_file(path, EasyDict())


def build(cfg, block, logger):
    from pcdet.datasets import build_dataloader
    from pcdet.datasets.point_calibration import source_data_config
    ds, _, _ = build_dataloader(dataset_cfg=source_data_config(cfg, block), class_names=cfg.CLASS_NAMES, batch_size=1,
                                dist=False, workers=0, logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    return ds


def calibrate(cfg, block, ds, logger):
    """Install the calibration exactly as train.py does for one source block; return (src, tgt, rate, processor cfg)."""
    from pcdet.datasets.point_calibration import calibration_reference, link_point_calibration, source_data_config
    dc = source_data_config(cfg, block)
    assert dc.get('HIST_DIST_ON_THE_FLY', False) and dc.get('HIST_DIST_REFERENCE_CFG', None), 'not a calibrated EQ block'
    reference, pc_range = calibration_reference(dc, ds, None, logger=logger)
    src, tgt = link_point_calibration(ds, reference, num_frames=dc.get('HIST_DIST_FRAMES', 1000),
                                      num_bins=dc.get('HIST_DIST_BINS', 50), max_dist=dc.get('HIST_DIST_MAX_DIST', 75.0),
                                      logger=logger, fov_degree=dc.get('HIST_DIST_FOV_DEGREE', None),
                                      fov_heading=dc.get('HIST_DIST_FOV_HEADING', 0.0),
                                      skip_point_budget=dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
    pcfg = next(p for p in dc.DATA_PROCESSOR if p.NAME == 'sample_points_hist_based')
    return np.asarray(src), np.asarray(tgt), np.asarray(ds.data_processor.per_bin_sample_rate(pcfg)), pcfg


def head_for(cfg, dc, ds):
    """CenterHead's target assigner without its constructor, which moves the head to the GPU (as
    analysis/factorswap_s2_target_dump.py builds it), so the targets can be dumped in a CPU job."""
    import torch
    from pcdet.models.dense_heads.center_head import CenterHead
    head = CenterHead.__new__(CenterHead)
    torch.nn.Module.__init__(head)
    head.model_cfg = cfg.MODEL.DENSE_HEAD
    head.class_names = list(cfg.CLASS_NAMES)
    head.class_names_each_head = [[c for c in names if c in cfg.CLASS_NAMES]
                                  for names in cfg.MODEL.DENSE_HEAD.CLASS_NAMES_EACH_HEAD]
    head.point_cloud_range = np.asarray(dc.POINT_CLOUD_RANGE, dtype=np.float32)
    head.voxel_size = ds.voxel_size
    head.separate_head_cfg = cfg.MODEL.DENSE_HEAD.SEPARATE_HEAD_CFG
    head.build_losses()
    stride = cfg.MODEL.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE
    return head, (ds.grid_size[:2] // stride)[::-1]


def seed_inside_getitem(cls, base=1000):
    """Every cls.__getitem__(i) first seeds np.random and random with base + i (both sides of a comparison draw alike)."""
    orig = cls.__getitem__

    def seeded(self, index):
        np.random.seed(base + int(index))
        random.seed(base + int(index))
        return orig(self, index)
    cls.__getitem__ = seeded
    return orig


def _dump(out, res):
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('src', 'tgt', 'rate', 'mismatches')}, indent=1))


# ---------------------------------------------------------------- subcommands

def identity(id_cfg_path, acc_cfg_path, block, n, out):
    _setup()
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    cfg_id, cfg_acc = load_cfg(id_cfg_path), load_cfg(acc_cfg_path)
    ds_id = build(cfg_id, block, logger)
    seed_inside_getitem(type(ds_id))
    src, tgt, rate, _ = calibrate(cfg_id, block, ds_id, logger)
    ds_acc = build(cfg_acc, block, logger)
    assert type(ds_acc) is type(ds_id) and len(ds_acc) == len(ds_id), (type(ds_acc), len(ds_acc), len(ds_id))
    mism = []
    frames = strided(len(ds_id), n)
    for j, i in enumerate(frames):
        assert frame_infos(ds_id)[i]['lidar_path'] == frame_infos(ds_acc)[i]['lidar_path']
        bad = compare_samples(ds_id[i], ds_acc[i])
        if bad:
            mism.append(dict(index=i, keys=bad))
        if j % 10 == 0:
            logger.info('identity %s frame %d / %d, mismatched so far %d' % (block, j, len(frames), len(mism)))
    res = dict(check='identity', cfg=id_cfg_path, against=acc_cfg_path, block=block, frames=len(frames),
               hist_equal=bool(np.array_equal(src, tgt)), rate_min=float(rate.min()), rate_max=float(rate.max()),
               frames_mismatched=len(mism), mismatches=mism, src=src.tolist(), tgt=tgt.tolist(), rate=rate.tolist())
    res['passed'] = bool(res['hist_equal'] and rate.min() == 1.0 and not mism)
    _dump(out, res)
    return 0 if res['passed'] else 1


def refcheck(ref_cfg_path, s_cfg_path, block, n, out):
    _setup()
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    ds_ref = build(load_cfg(ref_cfg_path), block, logger)
    ds_s = build(load_cfg(s_cfg_path), None, logger)
    where = {info['lidar_path']: j for j, info in enumerate(frame_infos(ds_s))}
    mism, missing = [], 0
    frames = strided(len(ds_ref), n)
    for c, i in enumerate(frames):
        j = where.get(frame_infos(ds_ref)[i]['lidar_path'], None)
        if j is None:
            missing += 1
            continue
        np.random.seed(1000 + i); random.seed(1000 + i)
        d1 = ds_ref[i]
        np.random.seed(1000 + i); random.seed(1000 + i)
        d2 = ds_s[j]
        bad = compare_samples(d1, d2)
        if bad:
            mism.append(dict(index=i, s_index=j, keys=bad))
        if c % 10 == 0:
            logger.info('refcheck %s frame %d / %d, mismatched so far %d' % (block, c, len(frames), len(mism)))
    res = dict(check='refcheck', cfg=ref_cfg_path, against=s_cfg_path, block=block, frames=len(frames),
               frames_not_in_s=missing, frames_mismatched=len(mism), mismatches=mism,
               passed=bool(not missing and not mism))
    _dump(out, res)
    return 0 if res['passed'] else 1


def boxes(eq_cfg_path, block, n, out):
    _setup()
    import torch
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    cfg = load_cfg(eq_cfg_path)
    ds = build(cfg, block, logger)
    np.random.seed(0); random.seed(0)
    src, tgt, rate, pcfg = calibrate(cfg, block, ds, logger)
    cal = calibration_check(src, tgt, rate)

    cap = {}
    queue = ds.data_processor.data_processor_queue
    names = [getattr(getattr(f, 'func', None), '__name__', '') for f in queue]
    assert names.count('sample_points_hist_based') == 1, names
    si = names.index('sample_points_hist_based')
    scfg = getattr(queue[si], 'keywords', {}).get('config') or {}
    # Emptied boxes are dropped either by a drop_empty_gt_boxes step right after the thinning (items 143 / 146) or by the
    # thinning step's own DROP_EMPTIED_GT_BOXES (item 151). Both ways the points and boxes are read around the thinning.
    assert scfg.get('DROP_EMPTIED_GT_BOXES', False) or names[si + 1:si + 2] == ['drop_empty_gt_boxes'], names

    def wrap(f, name):
        def g(data_dict):
            if name != 'sample_points_hist_based':
                return f(data_dict=data_dict)
            cap['before'] = data_dict['points'][:, :3].copy()
            cap['boxes_in'] = np.asarray(data_dict['gt_boxes']).copy()
            out = f(data_dict=data_dict)
            cap['after'] = out['points'][:, :3].copy()
            return out
        return g
    ds.data_processor.data_processor_queue = [wrap(f, nm) for f, nm in zip(queue, names)]

    def in_box(pts, b):
        if not len(b):
            return np.zeros(0, int)
        return roiaware_pool3d_utils.points_in_boxes_cpu(np.ascontiguousarray(pts, dtype=np.float32),
                                                         np.ascontiguousarray(b[:, :7], dtype=np.float32)).sum(1)

    k = len(cfg.CLASS_NAMES)
    held, emptied, unpointed = np.zeros(k, int), np.zeros(k, int), np.zeros(k, int)
    car_before, car_after, kept, nbefore, out_boxes = [], [], [], [], np.zeros(k, int)
    batches, cur, pos_tot, peak_tot = [], [], np.zeros(k, int), np.zeros(k, int)
    np.random.seed(0); random.seed(0)
    frames = strided(len(ds), n)
    for c, i in enumerate(frames):
        d = ds[i]
        b = cap['boxes_in']
        b = b[b[:, 7] > 0] if len(b) else b
        cb, ca = in_box(cap['before'], b), in_box(cap['after'], b)
        for cls in range(k):
            m = (b[:, 7] == cls + 1) if len(b) else np.zeros(0, bool)
            held[cls] += int((m & (cb > 0)).sum())
            emptied[cls] += int((m & (cb > 0) & (ca == 0)).sum())
            unpointed[cls] += int((m & (cb == 0)).sum())
            out_boxes[cls] += int(np.sum(d['gt_boxes'][:, 7] == cls + 1)) if len(d['gt_boxes']) else 0
        car = (b[:, 7] == 1) & (cb > 0) if len(b) else np.zeros(0, bool)
        car_before.extend(cb[car].tolist()); car_after.extend(ca[car].tolist())
        kept.append(len(cap['after']) / max(len(cap['before']), 1))
        nbefore.append(len(cap['before']))
        if len(batches) < 4:
            cur.append(d)
            if len(cur) == 3:
                batches.append(cur); cur = []
        if c % 50 == 0:
            logger.info('boxes %s frame %d / %d' % (block, c, len(frames)))
    # CenterHead's targets on the first batches (bug-prevention rule 4): positives per class against heatmap peaks.
    from pcdet.datasets.point_calibration import source_data_config
    head, fmap = head_for(cfg, source_data_config(cfg, block), ds)   # block None: a DATA_CONFIG row (item 146)
    for bt in batches:
        batch = ds.collate_batch(bt)
        t = head.assign_targets(torch.from_numpy(batch['gt_boxes']).float(), feature_map_size=list(fmap))
        gt = batch['gt_boxes']
        for h, hn in enumerate(head.class_names_each_head):
            for j, cname in enumerate(hn):
                cls = cfg.CLASS_NAMES.index(cname)
                pos_tot[cls] += int((gt[:, :, 7] == cls + 1).sum())
                peak_tot[cls] += int(t['heatmaps'][h][:, j].eq(1).sum())
    car_ok = pos_tot[0] > 0 and abs(peak_tot[0] - pos_tot[0]) <= PEAK_TOL * pos_tot[0]
    cb_, ca_ = np.asarray(car_before), np.asarray(car_after)
    res = dict(check='boxes', cfg=eq_cfg_path, block=block, frames=len(frames), calibration=cal,
               rate_min=float(rate.min()), rate_max=float(rate.max()),
               rate_median_populated=float(np.median(rate[(src > 0) & (tgt > 0)])),
               points_kept_mean=float(np.mean(kept)), points_before_mean=float(np.mean(nbefore)),
               per_class={cfg.CLASS_NAMES[c]: dict(boxes_with_points_before=int(held[c]), emptied_by_thinning=int(emptied[c]),
                                                    emptied_share=float(emptied[c] / max(held[c], 1)),
                                                    entering_without_points=int(unpointed[c]),
                                                    trained_boxes_per_frame=float(out_boxes[c] / len(frames)))
                          for c in range(k)},
               car_points_before_median=float(np.median(cb_)) if len(cb_) else None,
               car_points_after_median=float(np.median(ca_)) if len(ca_) else None,
               car_after_under_5_share=float(np.mean(ca_ < 5)) if len(ca_) else None,
               targets=dict(batches=len(batches), positives={cfg.CLASS_NAMES[c]: int(pos_tot[c]) for c in range(k)},
                            peaks={cfg.CLASS_NAMES[c]: int(peak_tot[c]) for c in range(k)}, car_peaks_match=bool(car_ok)),
               src=src.tolist(), tgt=tgt.tolist(), rate=rate.tolist())
    res['passed'] = bool(cal['passed'] and car_ok)
    _dump(out, res)
    return 0 if res['passed'] else 1


def gate(eq_json, ref_json, out):
    eq, ref = (json.load(open(p)) for p in (eq_json, ref_json))
    problems = []
    if not eq.get('calibrated') or not eq.get('in_grid') or eq.get('reference_block') != eq.get('block'):
        problems.append('EQ file is not the calibrated in-grid control of its own block')
    if ref.get('calibrated'):
        problems.append('reference file is calibrated')
    if eq.get('block') != ref.get('block'):
        problems.append('blocks differ: %s / %s' % (eq.get('block'), ref.get('block')))
    if eq['source']['points']['frames'] != ref['source']['points']['frames']:
        problems.append('frame counts differ')
    r = gate_reading(eq['source']['points']['mean'], ref['source']['points']['mean'], eq['edges'])
    v = gate_reading(eq['source']['voxels']['mean'], ref['source']['voxels']['mean'], eq['edges'])
    res = dict(check='gate', eq=eq_json, ref=ref_json, block=eq.get('block'), band=GATE_BAND, points=r,
               voxels_beside=dict(ratio=v['ratio'], frame_ratio=v['frame_ratio']),
               boxes_per_frame=dict(eq=eq['source'].get('boxes_per_frame'), ref=ref['source'].get('boxes_per_frame')),
               car_points_median=dict(eq=eq['source'].get('car_points_median'), ref=ref['source'].get('car_points_median')),
               problems=problems, passed=bool(r['passed'] and not problems))
    _dump(out, res)
    print('gate %s: EQ / S in-grid points per 5-m bin %s; 0-70 m %.3f; bins outside %s: %s; problems %s -> %s'
          % (res['block'], ' '.join('%.3f' % x for x in r['ratio']), r['frame_ratio'], GATE_BAND, r['bins_outside'],
             problems, 'PASS' if res['passed'] else 'FAIL'))
    return 0 if res['passed'] else 1


def frame_infos(ds):
    """The dataset's per-frame info list: `infos` (nuScenes, Waymo, Lyft) or `pandaset_infos` (PandaSet). PandaSet has no
    `infos`, so the identity check of item 151 died on it (job 42463)."""
    for name in ('infos', 'pandaset_infos', 'kitti_infos'):
        if hasattr(ds, name):
            return getattr(ds, name)
    raise AttributeError('%s has no per-frame info list (infos / pandaset_infos / kitti_infos)' % type(ds).__name__)


def cli_block(token):
    """The <block> argument: a DATA_CONFIGS entry, or '-' for a row with one DATA_CONFIG (item 151, P_s->P_f)."""
    return None if token == '-' else token


if __name__ == '__main__':
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == 'identity':
        sys.exit(identity(a[0], a[1], cli_block(a[2]), int(a[3]), a[4]))
    if cmd == 'refcheck':
        sys.exit(refcheck(a[0], a[1], cli_block(a[2]), int(a[3]), a[4]))
    if cmd == 'boxes':
        sys.exit(boxes(a[0], cli_block(a[1]), int(a[2]), a[3]))
    if cmd == 'gate':
        sys.exit(gate(a[0], a[1], a[2]))
    sys.exit(__doc__)
