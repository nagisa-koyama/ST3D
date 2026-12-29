"""PandarGT (flash) point arms of TRAIN_FACTOR_SWAP (ANALYSIS, training only; absent = unchanged): density and lattice at
nuScenes' value on a non-spinning sensor, for experiments_md 20261003_05 §5 item 73 (design fixed 2026-11-29 01:52 JST).
They run in loader_factor_swap.apply, on the loader's cloud after SHIFT_COOR and before augmentation, and return a KEEP
MASK, so x, y, z, the other columns and the boxes of the kept points are untouched. prepare_data's zero-point filter then
recounts (PandaSet stores no per-box count), as for the other point arms. Every draw is seeded by the frame key and the
arm (kitti_factor_swap.frame_rng), so the swapped training set is fixed: the same at every epoch and seed.

  RANGE_KEEP: {EDGES: [...], RATE: [...]}                                                   (row 1, C1: density)
      Keep a point with probability RATE[b] of its horizontal-radius bin b about the loader origin (EDGES in m,
      len(RATE) + 1; beyond the last edge, the last rate). KITTI's arm, ported.
  LATTICE_THIN: {ORIGIN: [x, y, z], EL0: deg, EL_STEP: deg, N_LINES: n, AZ_RES: deg, TOL: deg, KEEP_ALL: false}
      (row 2, P: nuScenes' lattice by geometry). Elevation and azimuth of each point about ORIGIN, the sensor's position
      in the loader frame, against a level plane. Lines sit at EL0 + k EL_STEP, k = 0 .. N_LINES - 1. A point belongs to
      line k = round((el - EL0) / EL_STEP) and azimuth bin floor(az / AZ_RES). Per (line, bin) cell, the one point
      nearest the line's elevation is kept, if it lies within TOL; every other point is dropped. Pure thinning about the
      sensor's own origin, so every kept point is a real return on a real ray. KEEP_ALL (the identity form, rule 8)
      runs the same geometry and keeps every point.
  LATTICE_COUNT: {<LATTICE_THIN's keys>, EDGES: [...], FULL: false}            (row 3, L: P's count at random)
      LATTICE_THIN's mask on the same frame gives P's count per horizontal-radius bin (EDGES). L keeps a uniformly
      random subset of the UNTHINNED cloud with exactly that count in each bin (latcount's definition, item 29), so L - P
      measures the arrangement at equal density. FULL (the identity form) keeps every point.
"""
import numpy as np

ARMS = ('RANGE_KEEP', 'LATTICE_THIN', 'LATTICE_COUNT')
LATTICE_KEYS = ('ORIGIN', 'EL0', 'EL_STEP', 'N_LINES', 'AZ_RES', 'TOL', 'KEEP_ALL')
KEYS = {'RANGE_KEEP': ('EDGES', 'RATE'), 'LATTICE_THIN': LATTICE_KEYS,
        'LATTICE_COUNT': LATTICE_KEYS + ('EDGES', 'FULL')}
REQUIRED = {'RANGE_KEEP': ('EDGES', 'RATE'), 'LATTICE_THIN': LATTICE_KEYS[:-1],
            'LATTICE_COUNT': LATTICE_KEYS[:-1] + ('EDGES',)}


def check_cfg(arm, sub):
    assert arm in ARMS, arm
    unknown = [k for k in sub.keys() if k not in KEYS[arm]]
    assert not unknown, '%s takes only %s, got %s' % (arm, KEYS[arm], unknown)
    missing = [k for k in REQUIRED[arm] if sub.get(k, None) is None]
    assert not missing, '%s needs %s' % (arm, missing)
    if arm == 'RANGE_KEEP':
        rate = np.asarray(sub['RATE'], dtype=np.float64)
        assert len(sub['EDGES']) == len(rate) + 1, 'RANGE_KEEP: len(EDGES) must be len(RATE) + 1'
        assert np.all((rate >= 0) & (rate <= 1)), 'RANGE_KEEP: rates are keep probabilities in [0, 1]'
    else:
        assert len(sub['ORIGIN']) == 3, '%s: ORIGIN is [x, y, z] in the loader frame' % arm
        assert float(sub['EL_STEP']) > 0 and float(sub['AZ_RES']) > 0 and int(sub['N_LINES']) > 0
        assert 0 < float(sub['TOL']) <= float(sub['EL_STEP']) / 2, '%s: 0 < TOL <= EL_STEP / 2' % arm


def _rng(frame_key, arm):
    from .kitti.kitti_factor_swap import frame_rng
    return frame_rng(frame_key, arm)


def _bins(points, edges):
    from .kitti.kitti_factor_swap import radius_bin
    return radius_bin(points[:, :2], edges)


def range_keep_mask(points, sub, frame_key):
    rate = np.asarray(sub['RATE'], dtype=np.float64)
    return _rng(frame_key, 'RANGE_KEEP').random(len(points)) < rate[_bins(points, sub['EDGES'])]


def lattice_geometry(points, sub):
    """Per point: line index k (-1 outside the N_LINES lines), azimuth bin, |el - line elevation| in degrees."""
    d = np.asarray(points[:, :3], dtype=np.float64) - np.asarray(sub['ORIGIN'], dtype=np.float64)
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el0, step = float(sub['EL0']), float(sub['EL_STEP'])
    k = np.rint((el - el0) / step).astype(np.int64)
    dev = np.abs(el - (el0 + k * step))
    k[(k < 0) | (k >= int(sub['N_LINES']))] = -1
    azb = np.floor(az / float(sub['AZ_RES'])).astype(np.int64)
    return k, azb, dev


def lattice_keep_mask(points, sub):
    n = len(points)
    if not n:
        return np.zeros(0, dtype=bool)
    k, azb, dev = lattice_geometry(points, sub)
    if sub.get('KEEP_ALL', False):
        return np.ones(n, dtype=bool)
    cand = np.nonzero((k >= 0) & (dev <= float(sub['TOL'])))[0]
    keep = np.zeros(n, dtype=bool)
    if not len(cand):
        return keep
    cell = k[cand] * (azb.max() - azb.min() + 1) + (azb[cand] - azb.min())
    order = np.lexsort((cand, dev[cand], cell))          # by cell, then nearest to the line, then by index
    first = np.ones(len(order), dtype=bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    keep[cand[order][first]] = True
    return keep


def lattice_count_mask(points, sub, frame_key):
    n = len(points)
    if sub.get('FULL', False) or not n:
        return np.ones(n, dtype=bool)
    p = lattice_keep_mask(points, {k: v for k, v in sub.items() if k in LATTICE_KEYS and k != 'KEEP_ALL'})
    b = _bins(points, sub['EDGES'])
    rng = _rng(frame_key, 'LATTICE_COUNT')
    keep = np.zeros(n, dtype=bool)
    for bb in np.unique(b):
        idx = np.nonzero(b == bb)[0]
        want = int(p[idx].sum())
        if want:
            keep[rng.choice(idx, size=want, replace=False)] = True
    return keep


def eval_range_keep(points, eval_swap, frame_key):
    """EVAL_FACTOR_SWAP on the Waymo and PandaSet loaders (ANALYSIS, evaluation only; absent = unchanged; experiments_md
    20261003_05 §5 item 133 M): RANGE_KEEP, and nothing else, on the EVALUATION cloud, to score a detector on val thinned the
    way h^eq's training clouds were (its per-bin rates, binned as sample_points_hist_based bins: horizontal radius about the
    loader origin, beyond the last edge the last rate). The draw is seeded by the frame key, so every row and rerun cuts a
    frame the same way, and the AdaBN statistics loader (eval mode) sees the same cut."""
    arms = [k for k in eval_swap.keys()]
    assert arms == ['RANGE_KEEP'], 'EVAL_FACTOR_SWAP on Waymo / PandaSet takes RANGE_KEEP only, got %s' % arms
    return apply_points(points, 'RANGE_KEEP', eval_swap, frame_key)


def apply_points(points, arm, cfg, frame_key):
    """The kept points (rows in their order) of one arm; cfg is the TRAIN_FACTOR_SWAP block."""
    sub = cfg[arm]
    check_cfg(arm, sub)
    if arm == 'RANGE_KEEP':
        m = range_keep_mask(points, sub, frame_key)
    elif arm == 'LATTICE_THIN':
        m = lattice_keep_mask(points, sub)
    else:
        m = lattice_count_mask(points, sub, frame_key)
    return points[m]
