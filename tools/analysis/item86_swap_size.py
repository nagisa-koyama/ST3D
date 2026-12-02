"""Item 86 (experiments_md 20261003_05 §5 item 86; this session's user 2026-12-02 「お願いします」 to the offer after the
PandarGT question; design fixed before any number): how much of each target's TRAINING data the density and label-range
swaps remove on Pandar64 (Table S1) and on PandarGT (item 73). ANALYSIS: target TRAIN labels are read (Car positives).
CPU; a Slurm CPU job from ST3D/tools inside the container.

    python analysis/item86_swap_size.py measure OUT.json [--stride 10] [--workers 8] [--hook_frames N (smoke only)]
    python analysis/item86_swap_size.py read OUT.json [READINGS.json]

Each row is the config its Table S1 / item 73 row trained on. Every frame goes through that row's TRAINING loader with
augmentation off, prepare_data included, so the cloud and the labels are what the detector was trained on. A row whose
DATA_CONFIG sets HIST_DIST_ON_THE_FLY (Pandar64's C1) first gets its histograms installed exactly as tools/train.py
does (with augmentation on, as in training); augmentation is switched off afterwards. The same strided TRAIN frames
are read for a target's oracle O and each of its rows, seeded per frame, and paired by frame_id.

Per frame: points (horizontal radius, 10 m bins) and Car POSITIVES (label == Car after prepare_data; the -99 ignore
footprint of R7 is counted apart, never as a positive), in two regions: the whole cloud and the evaluation cone
(|azimuth| < 30 deg, x > 0, about the loader origin, as item 73). Kept fraction = sum over frames of the row's count /
the same for O.

Reading (fixed before any number): each target in the region its terms were scored in (PandarGT: the cone; Pandar64:
the whole cloud, EVAL_FOV_FILTER False), Pandar64 in the cone beside. A step is "larger on PandarGT" if its kept
fraction is below Pandar64's. If both density (C1, points) and label range (R7, Car positives) are larger on PandarGT,
the two targets are consistent with "a larger swap, a larger term"; otherwise the manuscript does not attribute
PandarGT's larger terms to the swap size. Two targets cannot show a trend. P's kept fraction of points is printed
beside (the lattice term compares L and P at equal count, so it has no reading here).
Procedure checks (else that row is not read): PandarGT C1 in the cone, per bin within 10 % of its RATE and in total within
0.005 of what the rates give on the frames read (amended from 0.090 within 0.01 after the smoke, before any measured
number); PandarGT R7 in the cone 0.099 within 0.02 (item 73's stats.json); Pandar64 R7 whole 0.448 within 0.03 (its config header); Pandar64 C1's installed
histograms 100,679 / 24,719 points per frame within 1 % (job 28041's log). Tests: tests/test_item86_swap_size.py.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: E402,F401

EDGES = [0, 10, 20, 30, 40, 50, 60, 70, 1000]
CONE_HALF = 30.0
IGNORE = -99
REGIONS = ('whole', 'cone')
A, F, G = 'cfgs/da-ieee-access/', 'cfgs/da-ieee-access-analysis/factorswap-pandaset/', 'cfgs/da-ieee-access-analysis/item73/'
ROWS = {
    'Pandar64': {'O': A + 'centerpoint-pandaset-spin2spin.yaml',
                 'C1': A + 'centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml',
                 'P': A + 'centerpoint-ringpattern-pandaset2nuscenes.yaml',
                 'R7': F + 'centerpoint-factorswap-pandaset-r7-labelrange.yaml'},
    'PandarGT': {'O': A + 'centerpoint-pandaset-flash2flash.yaml',
                 'C1': G + 'centerpoint-item73-c1-density.yaml',
                 'P': G + 'centerpoint-item73-p-lattice.yaml',
                 'R7': G + 'centerpoint-item73-r7-labelrange.yaml'},
}
SCORED = {'Pandar64': 'whole', 'PandarGT': 'cone'}
# (target, row, kind, region): (recorded value, tolerance)
CHECKS = {('PandarGT', 'R7', 'car', 'cone'): (0.099, 0.02), ('Pandar64', 'R7', 'car', 'whole'): (0.448, 0.03)}
# Amended 2026-12-02 ~12:20 JST from the smoke (38026), before any number of the measurement: a RANGE_KEEP row's total kept
# fraction depends on the frames' range mix, so PandarGT C1 is checked per bin against its RATE (item 73's stats.json,
# the config's values) and its total against what those rates give on the frames read.
RATE_CHECKS = {('PandarGT', 'C1'): dict(kind='pts', region='cone', rel=0.10, total_abs=0.005,
                                        rate=[0.440, 0.034, 0.023, 0.016, 0.012, 0.0096, 0.010, 0.0072])}
HOOK_CHECKS = {('Pandar64', 'C1'): (100679.0, 24719.0, 0.01)}
STEPS = (('density', 'C1', 'pts'), ('label range', 'R7', 'car'))
# Car BEV terms per seed (s666, s667), as recorded: Table S1 (Pandar64) and item 73 (PandarGT)
TERMS = {'Pandar64': {'density': (19.24, 17.13), 'label range': (3.17, 3.26), 'lattice': (35.86, 35.07)},
         'PandarGT': {'density': (38.29, 42.04), 'label range': (15.31, 14.86), 'lattice': (18.75, 26.94)}}


def in_cone(xy):
    return (np.abs(np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))) < CONE_HALF) & (xy[:, 0] > 0)


def _hist(xy):
    return np.histogram(np.hypot(xy[:, 0], xy[:, 1]), bins=EDGES)[0].astype(np.int64)


def frame_counts(points, boxes, car_label):
    """Per-bin counts of points, Car positives and ignored boxes, whole cloud and cone."""
    out = {}
    pts = np.asarray(points)[:, :2]
    cone = in_cone(pts)
    out['pts'] = {'whole': _hist(pts).tolist(), 'cone': _hist(pts[cone]).tolist()}
    b = np.zeros((0, 8)) if boxes is None or len(boxes) == 0 else np.asarray(boxes)
    lab = b[:, 7].astype(np.int64) if len(b) else np.zeros(0, np.int64)
    for kind, m in (('car', lab == car_label), ('ign', lab == IGNORE)):
        xy = b[m, :2]
        c = in_cone(xy) if len(xy) else np.zeros(0, bool)
        out[kind] = {'whole': _hist(xy).tolist(), 'cone': _hist(xy[c]).tolist()}
    return out


def aggregate(frames):
    keys = ('pts', 'car', 'ign')
    return {k: {r: np.sum([f[k][r] for f in frames], axis=0).tolist() for r in REGIONS} for k in keys}


def kept(row, o, kind, region):
    """(total kept fraction, per-bin kept fractions; None where O has nothing)."""
    a, b = np.asarray(row[kind][region], float), np.asarray(o[kind][region], float)
    tot = float(a.sum() / b.sum()) if b.sum() > 0 else None
    return tot, [float(x / y) if y > 0 else None for x, y in zip(a, b)]


def problems_of(res):
    """Procedure-check failures as {(target, row): [messages]}."""
    out = {}
    for (t, r, kind, reg), (want, tol) in CHECKS.items():
        if t not in res or r not in res[t]['rows']:
            out.setdefault((t, r), []).append('%s %s not measured' % (t, r))
            continue
        got = kept(res[t]['rows'][r], res[t]['rows']['O'], kind, reg)[0]
        if got is None or abs(got - want) > tol:
            out.setdefault((t, r), []).append('%s %s %s kept in %s %s against %.3f (tolerance %.2f)' % (
                t, r, kind, reg, 'NA' if got is None else '%.4f' % got, want, tol))
    for (t, r), c in RATE_CHECKS.items():
        if t not in res or r not in res[t]['rows']:
            out.setdefault((t, r), []).append('%s %s not measured' % (t, r))
            continue
        tot, per = kept(res[t]['rows'][r], res[t]['rows']['O'], c['kind'], c['region'])
        o = np.asarray(res[t]['rows']['O'][c['kind']][c['region']], float)
        want = float((np.asarray(c['rate']) * o).sum() / o.sum()) if o.sum() > 0 else None
        if tot is None or want is None or abs(tot - want) > c['total_abs']:
            out.setdefault((t, r), []).append('%s %s total kept %s against %s from the rates on these frames' % (
                t, r, 'NA' if tot is None else '%.4f' % tot, 'NA' if want is None else '%.4f' % want))
        bad = [b for b, (k, q) in enumerate(zip(per, c['rate'])) if k is None or abs(k / q - 1) > c['rel']]
        if bad:
            out.setdefault((t, r), []).append('%s %s kept off its rate by more than %.0f %% in bins %s' % (
                t, r, 100 * c['rel'], bad))
    for (t, r), (src, tgt, rel) in HOOK_CHECKS.items():
        h = res.get(t, {}).get('hooks', {}).get(r)
        if not h:
            out.setdefault((t, r), []).append('%s %s: no histograms installed' % (t, r))
            continue
        for name, got, want in (('source', h['src_pts_per_frame'], src), ('reference', h['tgt_pts_per_frame'], tgt)):
            if abs(got / want - 1) > rel:
                out.setdefault((t, r), []).append('%s %s %s %.0f points per frame against %.0f (tolerance %.0f %%)' % (
                    t, r, name, got, want, 100 * rel))
    for t, v in res.items():
        for r, n in v.get('unpaired', {}).items():
            if n:
                out.setdefault((t, r), []).append('%s %s: %d frames not paired by frame_id' % (t, r, n))
    return out


def read(res):
    probs = problems_of(res)
    out = dict(problems={'%s %s' % k: v for k, v in probs.items()}, steps={}, beside={})
    for step, row, kind in STEPS:
        e = {}
        for t in ROWS:
            if (t, row) in probs or (t, 'O') in probs:
                e[t] = None
                continue
            v = res[t]['rows']
            e[t] = {reg: kept(v[row], v['O'], kind, reg) for reg in REGIONS}
        gt, p64 = e.get('PandarGT'), e.get('Pandar64')
        if gt is None or p64 is None:
            word = 'not read'
        else:
            g, p = gt[SCORED['PandarGT']][0], p64[SCORED['Pandar64']][0]
            word = 'larger on PandarGT' if g < p else 'not larger on PandarGT'
        out['steps'][step] = dict(row=row, kind=kind, kept=e, word=word)
    words = [s['word'] for s in out['steps'].values()]
    out['consistent'] = ('consistent with "a larger swap, a larger term"' if all(w == 'larger on PandarGT' for w in words)
                         else 'not read' if 'not read' in words else 'not consistent: do not attribute the size to the swap')
    for t in ROWS:
        v = res.get(t, {}).get('rows', {})
        if 'P' in v and 'O' in v and (t, 'P') not in probs:
            out['beside'][t] = {reg: kept(v['P'], v['O'], 'pts', reg) for reg in REGIONS}
    return out


def report(res, r):
    f = lambda x: 'NA' if x is None else '%.3f' % x  # noqa: E731
    L = ['item 86: what the density (C1) and label-range (R7) swaps remove from each target\'s TRAINING data',
         'kept fraction = row / oracle over the same frames; PandarGT scored in the cone, Pandar64 on the whole cloud']
    for t, v in res.items():
        L.append('  %s: %d frames (stride %d of %d)%s' % (t, v['frames'], v['stride'], v['train_frames'],
                 ''.join('; %s hook: source %.0f, reference %.0f points per frame, rate %.2f..%.2f' % (
                     r_, h['src_pts_per_frame'], h['tgt_pts_per_frame'], min(h['rate']), max(h['rate']))
                     for r_, h in v.get('hooks', {}).items())))
    if r['problems']:
        L.append('NOT READ: ' + '; '.join(m for v in r['problems'].values() for m in v))
    for step, s in r['steps'].items():
        L.append('\n== %s (%s, %s)' % (step, s['row'], 'points' if s['kind'] == 'pts' else 'Car positives'))
        for t in ROWS:
            k = s['kept'].get(t)
            if k is None:
                L.append('  %-9s not read' % t)
                continue
            for reg in REGIONS:
                L.append('  %-9s %-5s kept %s  per bin %s%s' % (t, reg, f(k[reg][0]), ' '.join(f(x) for x in k[reg][1]),
                                                             '   <- scored region' if reg == SCORED[t] else ''))
            tm = TERMS[t][step]
            L.append('  %-9s Car BEV term %+.2f / %+.2f (mean %+.2f)' % (t, tm[0], tm[1], sum(tm) / 2))
        L.append('  -> %s' % s['word'])
    L.append('\n%s (two targets: no trend)' % r['consistent'])
    for t, k in r['beside'].items():
        L.append('beside, P (lattice) kept points, %s: whole %s, cone %s' % (t, f(k['whole'][0]), f(k['cone'][0])))
    return '\n'.join(L)


# ---------------------------------------------------------------- loaders (container only)
DS = {}


def _quiet():
    import contextlib
    import io
    return contextlib.redirect_stdout(io.StringIO())


def _load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with _quiet():
        return cfg_from_yaml_file(path, EasyDict())


def _build(cfg, logger, training=True, dcfg=None):
    from pcdet.datasets import build_dataloader
    with _quiet():
        ds, _, _ = build_dataloader(dataset_cfg=dcfg or cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1,
                                    dist=False, workers=0, logger=logger, training=training,
                                    model_ontology=cfg.get('ONTOLOGY'))
    return ds


def install_hook(cfg, ds, logger, frames=None):
    """tools/train.py's global density calibration, for one source config (no foreground channel)."""
    from pcdet.datasets.point_calibration import (calibration_reference, calibration_target_config,
                                                  link_point_calibration, point_budget_after_correction)
    dc = cfg.DATA_CONFIG
    assert not dc.get('HIST_DIST_FOREGROUND_FROM_PSEUDO_LABELS', False), 'foreground calibration is not replicated'
    assert not point_budget_after_correction(dc.get('DATA_PROCESSOR', [])) or dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False)
    calib_cfg, split = calibration_target_config(cfg.DATA_CONFIG_TAR)
    calib_target = _build(cfg, logger, training=False, dcfg=calib_cfg)
    reference, pc_range = calibration_reference(dc, ds, calib_target, logger=logger)
    src, tgt = link_point_calibration(ds, reference, num_frames=frames or dc.get('HIST_DIST_FRAMES', 1000),
                                      num_bins=dc.get('HIST_DIST_BINS', 50), max_dist=dc.get('HIST_DIST_MAX_DIST', 75.0),
                                      logger=logger, fov_degree=dc.get('HIST_DIST_FOV_DEGREE', None),
                                      fov_heading=dc.get('HIST_DIST_FOV_HEADING', 0.0),
                                      skip_point_budget=dc.get('HIST_DIST_BEFORE_POINT_BUDGET', False), pc_range=pc_range)
    return dict(split=split, src_pts_per_frame=float(np.sum(src)), tgt_pts_per_frame=float(np.sum(tgt)),
                rate=[float(x) for x in ds.data_processor.per_bin_sample_rate()])


def _frame(args):
    t, r, i = args
    ds = DS[(t, r)]
    np.random.seed(i)
    d = ds[i]
    return t, r, i, '%s/%s' % (d.get('sequence', ''), d['frame_id']), frame_counts(d['points'], d.get('gt_boxes', None), ds._item86_car)


def _init_worker():
    import torch
    torch.set_num_threads(1)


def measure(out_path, stride, workers, hook_frames=None):
    import multiprocessing as mp
    os.chdir(TOOLS)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    res, jobs = {}, []
    for t, rows in ROWS.items():
        res[t] = {'rows': {}, 'hooks': {}, 'unpaired': {}, 'configs': rows}
        for r, path in rows.items():
            cfg = _load(path)
            ds = _build(cfg, logger)
            if cfg.DATA_CONFIG.get('HIST_DIST_ON_THE_FLY', False):
                res[t]['hooks'][r] = install_hook(cfg, ds, logger, hook_frames)
            ds.data_augmentor.data_augmentor_queue = []
            ds._item86_car = list(cfg.CLASS_NAMES).index('Car') + 1
            DS[(t, r)] = ds
        n = len(DS[(t, 'O')])
        assert all(len(DS[(t, r)]) == n for r in rows), '%s: rows differ in TRAIN frame count' % t
        idx = list(range(0, n, stride))
        res[t].update(frames=len(idx), stride=stride, train_frames=n)
        jobs += [(t, r, i) for r in rows for i in idx]
        print('%s: %d TRAIN frames, reading %d per row' % (t, n, len(idx)), flush=True)
    with mp.get_context('fork').Pool(workers, initializer=_init_worker) as pool:
        got = list(pool.imap(_frame, jobs, chunksize=4))
    by = {}
    for t, r, i, fid, c in got:
        by.setdefault(t, {}).setdefault(r, {})[i] = (fid, c)
    for t in ROWS:
        o = by[t]['O']
        for r in ROWS[t]:
            pairs = [i for i in o if by[t][r][i][0] == o[i][0]]
            res[t]['unpaired'][r] = len(o) - len(pairs)
            res[t]['rows'][r] = aggregate([by[t][r][i][1] for i in pairs])
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['measure', 'read'])
    ap.add_argument('out')
    ap.add_argument('readings', nargs='?')
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--hook_frames', type=int, default=None, help='SMOKE ONLY: fewer calibration frames (fails the check)')
    a = ap.parse_args(argv[1:])
    res = measure(a.out, a.stride, a.workers, a.hook_frames) if a.mode == 'measure' else json.loads(Path(a.out).read_text())
    r = read(res)
    print(report(res, r))
    if a.readings:
        Path(a.readings).write_text(json.dumps(r, indent=1))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
