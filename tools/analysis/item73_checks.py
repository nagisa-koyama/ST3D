"""Item 73's checks before any GPU row (experiments_md 20261003_05 §5 item 73, design fixed 2026-11-29 01:52 JST;
bug_prevention_checklist rules 4 and 8). Each swap row's config against the oracle config
(centerpoint-pandaset-flash2flash.yaml, R1's training block with flash val), through the REAL loaders. Any failed check
raises (exit 1). Row 8 (intensity) is checked by item72_intensity_checks.py --target pandagt.

  1. CONFIG: the row resolves to the oracle plus DATA_CONFIG.TRAIN_FACTOR_SWAP only; the oracle's training block, MODEL
     and OPTIMIZATION equal R1's (centerpoint-pandaset-flash2spin-115ep.yaml).
  2. IDENTITY (rule 8): the row's arm at its identity form (RATE 1, KEEP_ALL, FULL, pitch 0, scale 1, KEEP 1, background
     KEEP 1) over --frames strided TRAIN frames WITH augmentation, each frame seeded alike: points and labelled boxes
     equal the oracle's exactly.
  3. WHAT THE ARM CHANGES (the real arm, augmentation off, 10 strided TRAIN frames, before prepare_data and after it):
       RANGE_KEEP     per-bin kept share within 0.03 of RATE (bins with >= 2000 points); columns of kept rows unchanged
       LATTICE_THIN   every kept point within TOL of a line, at most one per cell; kept rows unchanged
       LATTICE_COUNT  per-bin count equal to LATTICE_THIN's on the same frame; kept rows unchanged
       PITCH_DEG      point count unchanged, points moved; boxes keep size and yaw
       GT_DIM_SCALE   Car dims x the factor, bottoms kept; points unchanged
       GT_IGNORE_*    only Car labels become -99 after prepare_data; points and boxes unchanged
       REGION_THIN    points inside the enlarged boxes unchanged, outside kept near 1/2
       REFLECTION_DROP (item 172) dropped returns are the darkest of their cell, none outside the cells, share near E
     plus, after prepare_data, positive and ignored box counts against the oracle (the target side).
  4. EVALUATION PATH: DATA_CONFIG_TAR equal to the oracle's; --frames strided val frames equal; the row's training block
     in evaluation mode equal (the key is training-gated).
ANALYSIS (target TRAIN labels are read); CPU; a Slurm CPU job from ST3D/tools:

    python analysis/item73_checks.py [--rows c1-density p-lattice ...] [--frames 40]
"""
import argparse
import contextlib
import copy
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
os.chdir(TOOLS)
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets import lattice_swap as ls  # noqa: E402
from pcdet.datasets.osens2_utils import enlarge_boxes, in_any_box  # noqa: E402
from pcdet.datasets.waymo import waymo_factor_swap as wfs  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

D = 'cfgs/da-ieee-access-analysis/item73/'
ORACLE = 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml'
R1 = 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml'
ROWS = ['c1-density', 'p-lattice', 'l-latcount', 'r5-pitch', 'r6-labelsize', 'r7-labelrange', 'r9-bg050']
IGN = common_utils.IGNORE_CLASS_LABEL
logger = common_utils.create_logger()
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


def load(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def build(cfg, dcfg, training=True, aug_off=False):
    with contextlib.redirect_stdout(io.StringIO()):
        ds, _, _ = build_dataloader(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                    logger=logger, training=training, model_ontology=cfg.get('ONTOLOGY'))
    if training and aug_off:
        ds.data_augmentor.data_augmentor_queue = []
    return ds


def item(ds, i, seed):
    np.random.seed(seed)
    return ds[i]


def raw_input(ds, i):
    keep = ds.prepare_data
    ds.prepare_data = lambda data_dict: data_dict
    try:
        return ds[i]
    finally:
        ds.prepare_data = keep


def strided(n, k):
    return np.unique(np.linspace(0, n - 1, k).astype(int))


def _flat(d, pre=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, pre + k + '.'))
        elif not k.endswith('_BASE_CONFIG_'):
            out[pre + k] = json.dumps(v, sort_keys=True, default=str)
    return out


def diff(a, b):
    fa, fb = _flat(a), _flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


def arm_of(swap):
    from pcdet.datasets import loader_factor_swap as lfs
    return lfs.arm_of(swap, 'pandaset')


def identity_form(cfg):
    c = copy.deepcopy(cfg)
    s = c.DATA_CONFIG.TRAIN_FACTOR_SWAP
    arm = arm_of(s)
    if arm == 'RANGE_KEEP':
        s.RANGE_KEEP.RATE = [1.0] * len(s.RANGE_KEEP.RATE)
    elif arm == 'LATTICE_THIN':
        s.LATTICE_THIN.KEEP_ALL = True
    elif arm == 'LATTICE_COUNT':
        s.LATTICE_COUNT.FULL = True
    elif arm == 'PITCH_DEG':
        s.PITCH_DEG = 0.0
        s.pop('PITCH_PROB', None)
    elif arm == 'GT_DIM_SCALE':
        s.GT_DIM_SCALE = {k: 1.0 for k in s.GT_DIM_SCALE}
    elif arm == 'GT_IGNORE_BY_RANGE':
        s.GT_IGNORE_BY_RANGE.KEEP = [1.0] * len(s.GT_IGNORE_BY_RANGE.KEEP)
    elif arm == 'REGION_THIN':
        s.REGION_THIN.KEEP = 1.0
    elif arm == 'REFLECTION_DROP':
        s.REFLECTION_DROP.E = {k: [0.0] * len(v) for k, v in s.REFLECTION_DROP.E.items()}
    return c, arm


def config_check(name, cfg, oracle, r1):
    d = diff(cfg, oracle)
    check(bool(d) and all(k.startswith('DATA_CONFIG.TRAIN_FACTOR_SWAP.') for k in d),
          '%s resolves to the oracle plus DATA_CONFIG.TRAIN_FACTOR_SWAP only (%d keys)' % (name, len(d)))


def identity_check(cfg, oracle, o_aug, n):
    icfg, arm = identity_form(cfg)
    s_ds = build(icfg, icfg.DATA_CONFIG)
    idx = strided(len(o_aug), n)
    same = 0
    for i in idx:
        o, s = item(o_aug, i, int(i)), item(s_ds, i, int(i))
        same += (o['points'].shape == s['points'].shape and np.array_equal(o['points'], s['points'])
                 and np.array_equal(o['gt_boxes'], s['gt_boxes']))
    print('  IDENTITY (%s at its identity form, augmentation ON, frames seeded alike): %d of %d TRAIN frames identical'
          % (arm, same, len(idx)))
    check(same == len(idx), 'identity form reproduces the oracle exactly (%s)' % arm)


def rows_kept_whole(o, s):
    """Every row of s is a row of o, in o's order (the arm only drops rows)."""
    if len(s) > len(o):
        return False
    oi = {row.tobytes(): j for j, row in enumerate(o)}
    js = [oi.get(row.tobytes(), -1) for row in s]
    return all(j >= 0 for j in js) and all(b > a for a, b in zip(js, js[1:]))


@contextlib.contextmanager
def spy_reflection():
    """Record what the loader hands REFLECTION_DROP and the mask it gets back."""
    from pcdet.datasets import reflection_drop as R
    calls, orig = [], R.keep_mask

    def spy(xyz, inten, cfg, key):
        keep, cell = orig(xyz, inten, cfg, key)
        calls.append(dict(keep=keep, cell=cell, inten=np.asarray(inten, dtype=np.float64)))
        return keep, cell
    R.keep_mask = spy
    try:
        yield calls
    finally:
        R.keep_mask = orig


def reflection_frame_ok(call, sub, per_bin):
    from pcdet.datasets import reflection_drop as R
    cell, keep, inten = call['cell'], call['keep'], call['inten']
    v, c = cell >= 0, np.where(cell >= 0, cell, 0)
    E, T = R.check_cfg(sub), np.nan_to_num(R._table(sub, 'T'), nan=-np.inf)
    n = np.bincount(cell[v], minlength=R.N_BINS * 2)
    per_bin[len(per_bin)] = (n, np.bincount(cell[v & ~keep], minlength=R.N_BINS * 2))
    return bool(keep[~v].all() and not ((~keep) & (inten > T[c])).any()
                and not (keep & v & (E[c] > 0) & (inten < T[c])).any())


def changes_check(cfg, oracle, o_off, n=10):
    s_ds = build(cfg, cfg.DATA_CONFIG, aug_off=True)
    swap = cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP
    arm = arm_of(swap)
    idx = strided(len(o_off), n)
    ok_rows, per_bin, notes = 0, {}, []
    pos_o = pos_s = ign_o = ign_s = 0
    fg = np.zeros(2)
    for i in idx:
        with spy_reflection() as calls:
            ro, rs = raw_input(o_off, i), raw_input(s_ds, i)
        po, ps = ro['points'], rs['points']
        if arm in ls.ARMS or arm in ('REGION_THIN', 'REFLECTION_DROP'):
            ok_rows += rows_kept_whole(po, ps)
        if arm == 'RANGE_KEEP':
            b = ls._bins(po, swap.RANGE_KEEP.EDGES)
            bs = ls._bins(ps, swap.RANGE_KEEP.EDGES)
            for bb in range(len(swap.RANGE_KEEP.RATE)):
                a, c = per_bin.get(bb, (0, 0))
                per_bin[bb] = (a + int((b == bb).sum()), c + int((bs == bb).sum()))
        elif arm == 'LATTICE_THIN':
            k, azb, dev = ls.lattice_geometry(ps, swap.LATTICE_THIN)
            cells = set(zip(k.tolist(), azb.tolist()))
            notes.append(bool(np.all(k >= 0) and np.all(dev <= swap.LATTICE_THIN.TOL + 1e-9) and len(cells) == len(ps)))
        elif arm == 'LATTICE_COUNT':
            sub = {kk: v for kk, v in swap.LATTICE_COUNT.items() if kk in ls.LATTICE_KEYS}
            p = ls.lattice_keep_mask(po, sub)
            b, bs = ls._bins(po, swap.LATTICE_COUNT.EDGES), ls._bins(ps, swap.LATTICE_COUNT.EDGES)
            notes.append(all(int((bs == bb).sum()) == int(p[b == bb].sum()) for bb in np.unique(b)))
        elif arm == 'PITCH_DEG':
            notes.append(len(po) == len(ps) and not np.array_equal(po[:, :3], ps[:, :3])
                         and np.allclose(ro['gt_boxes'][:, 3:7], rs['gt_boxes'][:, 3:7]))
        elif arm == 'GT_DIM_SCALE':
            names = wfs.model_names(ro['gt_names'], o_off.map_ontology_dataset_to_model)
            car = names == 'Car'
            f = float(swap.GT_DIM_SCALE['Car'])
            bo, bsx = ro['gt_boxes'], rs['gt_boxes']
            notes.append(np.array_equal(po, ps) and np.allclose(bsx[car, 3:6], bo[car, 3:6] * f, rtol=1e-5)
                         and np.allclose(bsx[car, 2] - bsx[car, 5] / 2, bo[car, 2] - bo[car, 5] / 2, atol=1e-4))
        elif arm == 'GT_IGNORE_BY_RANGE':
            notes.append(np.array_equal(po, ps) and np.array_equal(ro['gt_boxes'], rs['gt_boxes']))
        elif arm == 'REGION_THIN':
            m = float(swap.BOX_MARGIN)
            inside_o = in_any_box(po[:, :3], enlarge_boxes(ro['gt_boxes'][:, :7], m))
            inside_s = in_any_box(ps[:, :3], enlarge_boxes(rs['gt_boxes'][:, :7], m))
            notes.append(np.array_equal(po[inside_o], ps[inside_s]))
            per_bin.setdefault(0, [0, 0])
            per_bin[0][0] += int((~inside_o).sum()); per_bin[0][1] += int((~inside_s).sum())
        elif arm == 'REFLECTION_DROP':
            assert len(calls) == 1, 'the arm ran %d times on one frame' % len(calls)
            notes.append(np.array_equal(ps, po[calls[0]['keep']]) and np.array_equal(ro['gt_boxes'], rs['gt_boxes'])
                         and reflection_frame_ok(calls[0], swap.REFLECTION_DROP, per_bin))
            fg = fg + np.array([in_any_box(c[:, :3], np.asarray(ro['gt_boxes'])[:, :7]).sum() for c in (po, ps)])
        o, s = item(o_off, i, int(i)), item(s_ds, i, int(i))
        lo, lsx = o['gt_boxes'][:, -1], s['gt_boxes'][:, -1]
        pos_o += int((lo > 0).sum()); pos_s += int((lsx > 0).sum())
        ign_o += int((lo == IGN).sum()); ign_s += int((lsx == IGN).sum())
        if arm == 'GT_IGNORE_BY_RANGE':
            changed = lo != lsx
            car_label = cfg.CLASS_NAMES.index('Car') + 1
            notes.append(bool(np.all(lo[changed] == car_label) and np.all(lsx[changed] == IGN)))
    k = len(idx)
    print('  CHANGES (%s, real arm, augmentation off, %d TRAIN frames): positives %d -> %d, ignored %d -> %d' % (
        arm, k, pos_o, pos_s, ign_o, ign_s))
    if arm in ls.ARMS or arm in ('REGION_THIN', 'REFLECTION_DROP'):
        check(ok_rows == k, 'kept rows are the oracle\'s rows, unchanged and in order (%d of %d frames)' % (ok_rows, k))
    if arm == 'RANGE_KEEP':
        for bb, (a, c) in sorted(per_bin.items()):
            r = float(swap.RANGE_KEEP.RATE[bb])
            share = c / a if a else float('nan')
            print('    bin %d: %d -> %d points, share %.3f, rate %.3f' % (bb, a, c, share, r))
            if a >= 2000:
                check(abs(share - r) <= 0.03, 'bin %d kept share %.3f within 0.03 of rate %.3f' % (bb, share, r))
    elif arm == 'REGION_THIN':
        a, c = per_bin[0]
        print('    background points %d -> %d (share %.3f)' % (a, c, c / max(a, 1)))
        check(abs(c / max(a, 1) - float(swap.REGION_THIN.KEEP)) <= 0.03 and all(notes),
              'inside-box points unchanged, background kept near %.2f' % float(swap.REGION_THIN.KEEP))
    elif arm == 'REFLECTION_DROP':
        check(len(notes) == k and all(notes), 'dropped returns are the darkest of their cell, none outside the cells, '
              'boxes unchanged (%d of %d frames)' % (sum(notes), k))
        E = np.stack([swap.REFLECTION_DROP.E.ground, swap.REFLECTION_DROP.E.above], 1).reshape(-1)
        n, d = np.sum([v for v in per_bin.values()], axis=0)
        for c in np.flatnonzero(n):
            print('    bin %d %s: %d returns, dropped share %.4f, E %.4f' % (c // 2, ('ground', 'above')[c % 2], n[c],
                                                                             d[c] / n[c], E[c]))
            check(d[c] == 0 if E[c] == 0 else True, 'cell %d: nothing dropped where E = 0' % c)
        print('    dropped share of all classified returns %.4f, expected %.4f; of the points in annotated boxes %.4f' % (
            d.sum() / n.sum(), (E * n).sum() / n.sum(), 1 - fg[1] / max(fg[0], 1)))
        check(abs(d.sum() / n.sum() - (E * n).sum() / n.sum()) <= 0.015, 'dropped share near E')
    else:
        check(len(notes) > 0 and all(notes), '%s changes what it should and nothing else (%d checks)' % (arm, len(notes)))
    if arm in ('GT_DIM_SCALE', 'GT_IGNORE_BY_RANGE', 'PITCH_DEG'):
        check(pos_s + ign_s == pos_o + ign_o or arm == 'GT_DIM_SCALE',
              'the box set is the oracle\'s (positives + ignored %d vs %d)' % (pos_s + ign_s, pos_o + ign_o))
    if arm == 'GT_IGNORE_BY_RANGE':
        check(ign_s > ign_o, 'some Car boxes became IGNORE (%d -> %d)' % (ign_o, ign_s))


def eval_check(cfg, oracle, o_tar, n):
    check(cfg.DATA_CONFIG_TAR == oracle.DATA_CONFIG_TAR, 'DATA_CONFIG_TAR equal to the oracle\'s')
    s_tar = build(cfg, cfg.DATA_CONFIG_TAR, training=False)
    idx = strided(len(o_tar), n)
    same = 0
    for i in idx:
        o, s = item(o_tar, i, 0), item(s_tar, i, 0)
        same += np.array_equal(o['points'], s['points']) and np.array_equal(o['gt_boxes'], s['gt_boxes'])
    check(same == len(idx), 'evaluation loader: %d of %d val frames equal' % (same, len(idx)))
    s_tr = build(cfg, cfg.DATA_CONFIG, training=False)
    o_tr = build(oracle, oracle.DATA_CONFIG, training=False)
    idx = strided(len(o_tr), min(n, 10))
    same = sum(np.array_equal(item(o_tr, i, 0)['points'], item(s_tr, i, 0)['points']) for i in idx)
    check(same == len(idx), 'the row\'s training block in evaluation mode: %d of %d frames equal' % (same, len(idx)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', nargs='+', default=ROWS)
    ap.add_argument('--frames', type=int, default=40)
    a = ap.parse_args()
    oracle, r1 = load(ORACLE), load(R1)
    for blk in ('DATA_CONFIG', 'MODEL', 'OPTIMIZATION'):
        d = diff(oracle[blk], r1[blk])
        check(not d, 'oracle config\'s %s equals R1\'s (29328 / 29603)%s' % (blk, '' if not d else ': %s' % d[:5]))
    o_aug = build(oracle, oracle.DATA_CONFIG)
    o_off = build(oracle, oracle.DATA_CONFIG, aug_off=True)
    o_tar = build(oracle, oracle.DATA_CONFIG_TAR, training=False)
    for name in a.rows:
        path = D + 'centerpoint-item73-%s.yaml' % name
        print('== item 73 checks, %s (%s)' % (name, path), flush=True)
        cfg = load(path)
        config_check(name, cfg, oracle, r1)
        identity_check(cfg, oracle, o_aug, a.frames)
        changes_check(cfg, oracle, o_off)
        eval_check(cfg, oracle, o_tar, a.frames)
    print('== %s' % ('ALL PASSED' if not FAILS else 'FAILED: %d (%s)' % (len(FAILS), '; '.join(FAILS))), flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
