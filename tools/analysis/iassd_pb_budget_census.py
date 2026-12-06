"""Rule PB census (experiments_md 20261024_05; T05 §5, "Rule PB, FIXED 15:53 JST"): the in-range point count that
ENTERS a fixed-budget IA-SSD config's budget step, per data block, and the budget the rule derives from it. CPU only.

Rule PB, item 2: each data block's NUM_POINTS = the smallest multiple of 4,096 >= the 99th percentile of the block's
in-range point count entering the budget step (after every processor before it, the row's operators and augmentation
included), on 1,000 strided frames of the block's TRAIN split; the eval block takes the target TRAIN split's value; val
never sets a value. This tool measures exactly that and nothing is tuned:

- A TRAINING block (`DATA_CONFIG` or one `DATA_CONFIGS` key) is built in training mode, augmentation on, as train.py
  builds it; a `HIST_DIST_ON_THE_FLY` block first gets its density calibration installed as train.py does
  (`calibration_target_config` of the target, `HIST_DIST_FRAMES`, `HIST_DIST_BEFORE_POINT_BUDGET` honoured).
- The EVAL block (`DATA_CONFIG_TAR`) is built in evaluation mode, as test.py builds it, on the target's TRAIN split
  (`calibration_target_config(..., 'train')`: DATA_SPLIT / INFO_PATH 'train' copied into 'test'). `--split val`
  describes the evaluated split instead; such a run is labelled DESCRIPTIVE and its budget field is not a PB value.
- Frames: `range(0, n, max(1, n // frames))[:frames]`, the stride `compute_range_histogram` and `emptied_boxes.py` use.
- The budget step is the first `sample_points` / `sample_points_by_voxels` whose NUM_POINTS for the mode is not -1. The
  hook records the cloud it receives (every processor before it has run), then runs the step unchanged. A budget step
  not preceded by `mask_points_and_boxes_outside_range` is refused: the count would not be an in-range count.

Recorded per frame: points entering the step (`n_in`), distinct xyz positions among them and their multiplicity
histogram, and the occupied voxels at the authors' voxel step (0.1 x 0.1 x 0.15 m over POINT_CLOUD_RANGE; rule PB item 5,
the cost fallback, applies P99 to that step's output). Derived (exact expectations, no second sampling pass):
- the real-point fraction a budget B keeps = E[distinct positions out] / n_in, where a frame above B is sampled WITHOUT
  replacement (a position held k times is missed with probability prod_{i<k} (n-B-i)/(n-i)) and a frame at or below B
  keeps every row and is padded with copies (`DataProcessor.sample_points`);
- copies per distinct point = B / E[distinct positions out];
- the share of frames above B (subsampled).

    python analysis/iassd_pb_budget_census.py --cfg_file <cfg> --block <DATA_CONFIG | DATA_CONFIGS key | DATA_CONFIG_TAR>
        [--split train|val] [--frames 1000] [--workers 8] [--out <json>]

Opt-in, absent by default (experiments_md 20261025_01, the PL-IA row; T05 §5 PL-IA design): `--target_training --ps_label
<pkl> --prog_aug epoch0|last` measures a SELF-TRAINING target block (`DATA_CONFIG_TAR` with USE_PSEUDO_LABEL) in its
TRAINING view, as train.py / train_model_st build it: training mode, augmentation on, the pseudo-labels of <pkl> installed
(self_training_utils.PSEUDO_LABELS + dataset.set_pseudo_labels, as train_model_st does), on the target's TRAIN split. The
augmentor is at PROG_AUG epoch 0 (`epoch0`) or at its last intensity (`last`: re_prepare(intensity=SCALE) called once
per UPDATE_AUG entry, the calls train_model_st has made by its last epoch; re_prepare compounds). Labels never set a
value: they change which object points survive the zero-point filter and ROS (the cloud entering the budget).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET_STEPS = ('sample_points', 'sample_points_by_voxels')
PB_STEP = 4096                  # rule PB item 2: a multiple of 4,096
OLD_BUDGET = 16384              # the 16,384-budget protocol
VOXEL = (0.1, 0.1, 0.15)        # the authors' voxel step (iassd-sourceonly-waymo2waymo-vox65k.yaml)


# ------------------------------------------------------------------------------------------------ pure functions
def pb_budget(p99, step=PB_STEP):
    """The smallest multiple of `step` >= p99 (rule PB item 2)."""
    if not np.isfinite(p99) or p99 < 0:
        raise ValueError('p99 must be a finite non-negative count, got %r' % (p99,))
    return int(max(1, math.ceil(float(p99) / step)) * step)


def strided_indices(n, frames):
    """`range(0, n, max(1, n // frames))[:frames]`: the stride of compute_range_histogram / emptied_boxes.py."""
    return list(range(0, n, max(1, n // frames)))[:frames]


def multiplicity_histogram(xyz):
    """{k: number of distinct positions held by exactly k rows} for an (N, 3) array."""
    if len(xyz) == 0:
        return {}
    _, counts = np.unique(np.ascontiguousarray(xyz, dtype=np.float32), axis=0, return_counts=True)
    ks, hs = np.unique(counts, return_counts=True)
    return {int(k): int(h) for k, h in zip(ks, hs)}


def expected_distinct_out(n_in, mult_hist, budget):
    """E[distinct positions in the output of sample_points(budget)] for a cloud of n_in rows with `mult_hist`."""
    u_in = sum(mult_hist.values())
    if n_in <= budget:          # every row kept, the rest are copies of them
        return float(u_in)
    total = 0.0
    for k, h in mult_hist.items():
        miss = 1.0
        for i in range(int(k)):
            miss *= (n_in - budget - i) / (n_in - i)
        total += h * (1.0 - max(miss, 0.0))
    return total


def occupied_voxels(xyz, pc_range, voxel=VOXEL):
    """Occupied voxels of the authors' voxel step (cap not applied) for points inside pc_range."""
    if len(xyz) == 0:
        return 0
    lo = np.asarray(pc_range[:3], dtype=np.float64)
    hi = np.asarray(pc_range[3:6], dtype=np.float64)
    vs = np.asarray(voxel, dtype=np.float64)
    dims = np.round((hi - lo) / vs).astype(np.int64)
    c = np.floor((np.asarray(xyz[:, :3], dtype=np.float64) - lo) / vs).astype(np.int64)
    ok = ((c >= 0) & (c < dims)).all(axis=1)
    c = c[ok]
    key = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    return int(len(np.unique(key)))


def summarize(rows, budget=None, old_budget=OLD_BUDGET):
    """Distribution of n_in, the PB budget, and what a budget keeps. `budget` defaults to the PB value of these rows."""
    n = np.array([r['n_in'] for r in rows], dtype=np.float64)
    vox = np.array([r['vox'] for r in rows], dtype=np.float64)
    p99 = float(np.percentile(n, 99))
    b = pb_budget(p99) if budget is None else int(budget)

    def kept(B):
        d = np.array([expected_distinct_out(r['n_in'], r['mult'], B) for r in rows])
        frac = d / np.maximum(n, 1)
        return d, frac

    d_old, f_old = kept(old_budget)
    d_pb, f_pb = kept(b)
    copies = b / np.maximum(d_pb, 1e-9)
    u = np.array([sum(r['mult'].values()) for r in rows], dtype=np.float64)
    return dict(
        frames=len(rows),
        n_in=dict(median=float(np.median(n)), p90=float(np.percentile(n, 90)), p99=p99, max=float(n.max()),
                  min=float(n.min()),
                  p99_lower=float(np.percentile(n, 99, method='lower')),
                  p99_higher=float(np.percentile(n, 99, method='higher'))),
        input_duplicate_share=float(1.0 - u.sum() / max(n.sum(), 1)),
        pb_budget=b,
        pb_budget_if_p99_lower=pb_budget(float(np.percentile(n, 99, method='lower'))),
        pb_budget_if_p99_higher=pb_budget(float(np.percentile(n, 99, method='higher'))),
        old=dict(budget=old_budget, real_point_fraction_median=float(np.median(f_old)),
                 real_point_fraction_mean=float(np.mean(f_old)), subsampled_share=float(np.mean(n > old_budget)),
                 copies_per_distinct_median=float(np.median(old_budget / np.maximum(d_old, 1e-9)))),
        pb=dict(budget=b, real_point_fraction_median=float(np.median(f_pb)), real_point_fraction_min=float(f_pb.min()),
                subsampled_share=float(np.mean(n > b)),
                copies_per_distinct_median=float(np.median(copies)),
                copies_per_distinct_p10=float(np.percentile(copies, 10)),
                copies_per_distinct_p90=float(np.percentile(copies, 90)),
                frames_below_half_budget=int((n < b / 2).sum())),
        voxel_step=dict(voxel=list(VOXEL), occupied_median=float(np.median(vox)), occupied_p90=float(np.percentile(vox, 90)),
                        occupied_p99=float(np.percentile(vox, 99)), occupied_max=float(vox.max()),
                        pb_budget_on_voxel_output=pb_budget(float(np.percentile(vox, 99))),
                        kept_by_voxel_step_median=float(np.median(vox / np.maximum(n, 1)))),
    )


def budget_step_index(queue, mode):
    """Index of the first fixed-count budget step in a DataProcessor queue (functools.partial entries)."""
    for i, f in enumerate(queue):
        func = getattr(f, 'func', None)
        if func is not None and func.__name__ in BUDGET_STEPS and f.keywords['config'].NUM_POINTS[mode] != -1:
            return i
    raise RuntimeError('no fixed-count budget step in the processor queue')


def check_range_mask_first(queue, at):
    names = [getattr(getattr(f, 'func', None), '__name__', '?') for f in queue[:at]]
    if 'mask_points_and_boxes_outside_range' not in names:
        raise RuntimeError('budget step at %d is not preceded by mask_points_and_boxes_outside_range (%s): its input '
                           'is not an in-range count' % (at, names))
    return names


# ------------------------------------------------------------------------------------------------ dataset plumbing
_STATE = {}


def _hook(ds):
    q = ds.data_processor.data_processor_queue
    at = budget_step_index(q, ds.data_processor.mode)
    before = check_range_mask_first(q, at)
    f = q[at]
    rec = {}

    def wrapped(data_dict=None, _f=f):
        rec['xyz'] = np.asarray(data_dict['points'][:, :3], dtype=np.float32).copy()
        return _f(data_dict=data_dict)

    q[at] = wrapped
    return rec, f.func.__name__, dict(f.keywords['config'].NUM_POINTS), before


def _work(args):
    chunk, seed = args
    ds, rec, pcr = _STATE['ds'], _STATE['rec'], _STATE['pcr']
    np.random.seed(seed)
    out = []
    for i in chunk:
        t0 = time.time()
        rec.clear()
        ds[i]
        xyz = rec['xyz']
        out.append(dict(idx=int(i), n_in=int(len(xyz)), mult=multiplicity_histogram(xyz),
                        vox=occupied_voxels(xyz, pcr), sec=round(time.time() - t0, 3)))
    return out


def augmentor_state(ds):
    """The intensity-scaled augmentor parameters, as a compact string (what PROG_AUG changes)."""
    keys = ('SCALE_UNIFORM_NOISE', 'ROT_UNIFORM_NOISE', 'WORLD_ROT_ANGLE', 'WORLD_SCALE_RANGE')
    out = []
    for c in ds.data_augmentor.augmentor_configs.AUG_CONFIG_LIST:
        if c.NAME in ds.data_augmentor.augmentor_configs.DISABLE_AUG_LIST:
            continue
        for k in keys:
            if k in c:
                v = c[k]
                v = {n: [round(float(x), 4) for x in iv] for n, iv in v.items()} if isinstance(v, dict) else \
                    [round(float(x), 4) for x in v]
                out.append('%s.%s=%s' % (c.NAME, k, v))
    return '; '.join(out)


def build_target_training_block(cfg, logger, ps_label, prog_aug):
    """`--target_training`: the self-training target block in its training view (train.py / train_model_st)."""
    import pickle
    from pcdet.datasets import build_dataloader
    from pcdet.utils import self_training_utils
    blk = cfg.DATA_CONFIG_TAR
    if not blk.get('USE_PSEUDO_LABEL', False):
        raise ValueError('--target_training needs DATA_CONFIG_TAR.USE_PSEUDO_LABEL (a self-training target block)')
    ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    labels = pickle.load(open(ps_label, 'rb'))
    self_training_utils.PSEUDO_LABELS.clear()
    self_training_utils.PSEUDO_LABELS.update(labels)
    ds.set_pseudo_labels(self_training_utils.PSEUDO_LABELS)
    pa = cfg.SELF_TRAIN.get('PROG_AUG', None)
    n_updates = 0
    if prog_aug == 'last':
        if not (pa and pa.ENABLED):
            raise ValueError('--prog_aug last: the config has no enabled SELF_TRAIN.PROG_AUG')
        n_updates = len(pa.UPDATE_AUG)
        for _ in range(n_updates):     # train_model_st's calls at each UPDATE_AUG epoch (re_prepare compounds)
            ds.data_augmentor.re_prepare(augmentor_configs=None, intensity=pa.SCALE)
    elif prog_aug != 'epoch0':
        raise ValueError('--prog_aug must be epoch0 or last')
    allb = [np.asarray(v['gt_boxes']).reshape(-1, 9) for v in labels.values()]
    lab = np.concatenate(allb)[:, 7] if allb else np.zeros(0)
    how = ('SELF-TRAINING target, training mode, augmentation on (train.py / train_model_st), train split; pseudo-labels '
           '%s installed (%d frames; per frame %s); PROG_AUG %s (%d re_prepare calls x %s): %s' % (
               ps_label, len(labels),
               {int(c): round(float((lab == c).sum()) / max(len(labels), 1), 3) for c in np.unique(lab)},
               prog_aug, n_updates, pa.SCALE if pa else None, augmentor_state(ds)))
    return ds, blk, how


def build_block(cfg, block, split, logger, calib_frames=None, target_training=False, ps_label=None, prog_aug=None):
    from pcdet.datasets import build_dataloader
    from pcdet.datasets.point_calibration import calibration_target_config, link_point_calibration
    if target_training:
        if block != 'DATA_CONFIG_TAR' or split != 'train' or not ps_label or prog_aug is None:
            raise ValueError('--target_training: --block DATA_CONFIG_TAR, --split train, --ps_label and --prog_aug')
        return build_target_training_block(cfg, logger, ps_label, prog_aug)
    if ps_label or prog_aug:
        raise ValueError('--ps_label / --prog_aug only with --target_training')
    if block == 'DATA_CONFIG_TAR':
        blk = cfg.DATA_CONFIG_TAR
        if split == 'train':
            blk, _ = calibration_target_config(blk, 'train')
        ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                    logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY', None))
        return ds, blk, 'evaluation mode (test.py), %s split' % split
    if split != 'train':
        raise ValueError('a training block is measured on its TRAIN split only')
    blk = cfg.DATA_CONFIG if block == 'DATA_CONFIG' else cfg.DATA_CONFIGS[block]
    ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    how = 'training mode, augmentation on (train.py), train split'
    if blk.get('HIST_DIST_ON_THE_FLY', False):
        tcfg, tsplit = calibration_target_config(cfg.DATA_CONFIG_TAR)
        tcal, _, _ = build_dataloader(dataset_cfg=tcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                      workers=0, logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY', None))
        nf = calib_frames or blk.get('HIST_DIST_FRAMES', 1000)
        # As train.py: the reference is the target view unless HIST_DIST_REFERENCE_CFG names another training arm, and
        # HIST_DIST_IN_GRID counts inside the grid (item 98's count-matched row L; both keys absent: exactly as before).
        from pcdet.datasets import point_calibration as pcal
        reference, pc_range = pcal.calibration_reference(blk, ds, tcal, logger=logger)
        link_point_calibration(ds, reference, num_frames=nf, num_bins=blk.get('HIST_DIST_BINS', 50),
                               max_dist=blk.get('HIST_DIST_MAX_DIST', 75.0), logger=logger,
                               fov_degree=blk.get('HIST_DIST_FOV_DEGREE', None),
                               fov_heading=blk.get('HIST_DIST_FOV_HEADING', 0.0),
                               skip_point_budget=blk.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
        rate = ds.data_processor.per_bin_sample_rate()
        ref_cfg = blk.get('HIST_DIST_REFERENCE_CFG', None)
        what = ('reference %s, training mode%s' % (ref_cfg, ', in grid' if pc_range is not None else '') if ref_cfg
                else 'target %s split%s' % (tsplit, ', in grid' if pc_range is not None else ''))
        how += '; density calibration installed as train.py (%d frames, %s, rate %.3f..%.3f)' % (
            nf, what, float(rate.min()), float(rate.max()))
        del tcal
    return ds, blk, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--block', required=True)
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--frames', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--calib_frames', type=int, default=None, help='default: the block HIST_DIST_FRAMES (train.py)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--target_training', action='store_true',
                    help='opt-in (PL-IA): measure DATA_CONFIG_TAR in its self-training TRAINING view; needs --ps_label '
                         'and --prog_aug')
    ap.add_argument('--ps_label', default=None, help='with --target_training: the pseudo-label pkl to install')
    ap.add_argument('--prog_aug', default=None, choices=['epoch0', 'last'],
                    help='with --target_training: the PROG_AUG state (epoch 0, or after every UPDATE_AUG re_prepare)')
    a = ap.parse_args()
    os.chdir(TOOLS)
    sys.path.insert(0, TOOLS)
    import _init_path  # noqa: F401
    import logging
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    logger = logging.getLogger('pb_census'); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    cfg = cfg_from_yaml_file(a.cfg_file, EasyDict())
    t0 = time.time()
    np.random.seed(a.seed)
    ds, blk, how = build_block(cfg, a.block, a.split, logger, a.calib_frames, a.target_training, a.ps_label, a.prog_aug)
    rec, step_name, old_np, before = _hook(ds)
    idx = strided_indices(len(ds), a.frames)
    _STATE.update(ds=ds, rec=rec, pcr=np.asarray(blk.POINT_CLOUD_RANGE, dtype=np.float64))
    chunks = [idx[k::a.workers] for k in range(a.workers)]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.workers) as pool:
            parts = pool.map(_work, [(c, a.seed * 1000 + k) for k, c in enumerate(chunks)])
    else:
        parts = [_work((chunks[0], a.seed * 1000))]
    rows = sorted([r for p in parts for r in p], key=lambda r: r['idx'])
    summ = summarize(rows)
    res = dict(cfg_file=a.cfg_file, block=a.block, split=a.split, built=how, dataset=type(ds).__name__,
               dataset_len=len(ds), budget_step=step_name, steps_before_budget=before, parent_num_points=old_np,
               pb_value=(a.split == 'train'), seconds=round(time.time() - t0, 1), summary=summ,
               **(dict(target_training=True, ps_label=a.ps_label, prog_aug=a.prog_aug) if a.target_training else {}),
               frames=[dict(idx=r['idx'], n_in=r['n_in'], u_in=sum(r['mult'].values()), vox=r['vox'], sec=r['sec'])
                       for r in rows])
    s = summ
    print('%s [%s, %s] %s' % (os.path.basename(a.cfg_file), a.block, a.split, how))
    print('  %d of %d frames; budget step %s (parent NUM_POINTS %s) after %s' % (
        s['frames'], len(ds), step_name, old_np, before))
    print('  points entering the budget step: median %.0f, p90 %.0f, p99 %.0f, max %.0f (min %.0f)' % (
        s['n_in']['median'], s['n_in']['p90'], s['n_in']['p99'], s['n_in']['max'], s['n_in']['min']))
    print('  PB budget %d%s (p99 lower/higher -> %d / %d); old %d keeps real-point fraction median %.3f' % (
        s['pb_budget'], '' if a.split == 'train' else ' [DESCRIPTIVE: val never sets a value]',
        s['pb_budget_if_p99_lower'], s['pb_budget_if_p99_higher'], OLD_BUDGET, s['old']['real_point_fraction_median']))
    print('  under %d: subsampled %.1f%% of frames, copies per distinct point median %.2f (p10 %.2f, p90 %.2f), '
          'frames below half the budget %d' % (s['pb']['budget'], 100 * s['pb']['subsampled_share'],
                                                s['pb']['copies_per_distinct_median'], s['pb']['copies_per_distinct_p10'],
                                                s['pb']['copies_per_distinct_p90'], s['pb']['frames_below_half_budget']))
    print('  voxel step (0.1 x 0.1 x 0.15 m, no cap): occupied median %.0f, p99 %.0f, max %.0f -> %d' % (
        s['voxel_step']['occupied_median'], s['voxel_step']['occupied_p99'], s['voxel_step']['occupied_max'],
        s['voxel_step']['pb_budget_on_voxel_output']))
    print('  input duplicate share %.4f; %.1f s' % (s['input_duplicate_share'], res['seconds']))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
        print('  wrote', a.out)


if __name__ == '__main__':
    main()
