"""Item 98's x4 Pandar64 rows C1 / L: the density calibration each trains with, against the CenterPoint cell it twins, and
the identity forms of the Pandar64 swap keys (experiments_md 20261003_05 §5 item 98; ANALYSIS; CPU, about 30 min). From
ST3D/tools inside the container:

    python analysis/item98_pandar64_calibration_check.py [--parts calibration identity] [--frames 1000]
        [--identity_frames 40] [--override ROW=PATH ...] [--identity_fov LO HI]   # the last two: wrong-input runs only

- calibration (HIST_DIST_ON_THE_FLY): each row's training block is built in training mode and calibrated exactly as train.py
  does it (analysis/item98_lyft_calibration_check.on_the_fly: calibration_target_config of DATA_CONFIG_TAR,
  calibration_reference, link_point_calibration with HIST_DIST_FRAMES, HIST_DIST_BEFORE_POINT_BUDGET and HIST_DIST_IN_GRID),
  after np.random.seed(666), the rows' seed. Source and reference points per frame, the rate range and the bins below 1 are
  compared with the lines the CenterPoint cell logged (C1 28041: 100,679 -> 24,719 points per frame, rate 0.04..3.12, 46 of
  50 bins below 1; L 31539: 96,513 -> 15,377 in the grid, rate 0.08..0.42, 50 of 50): points per frame within 1 %, range
  ends within 0.02 (the log prints two decimals), bins below 1 within 1. Rule PB's x1 C1 30447 logged C1's four values too.
- identity (bug_prevention_checklist rule 8), over --identity_frames strided TRAIN frames of the x4 Pandar64 oracle's block:
  (a) O + RING_FOV_CUT (the C1 / L rows' LABEL_CACHE and SPACING_DEG) with a field of view holding all 64 channels,
  [-90, 90] deg, gives O's points (order included) and gt_boxes exactly, augmentation and budget on, np.random seeded per
  frame for both (the cut draws no random number); (b) O + sample_points_hist_based (the rows' MIN_HIST_BIN_FRACTION) with
  the source histogram installed as its own target keeps every point, augmentation on and budget off (the step draws one
  random number per point, so the shuffle that follows differs: rows compared as sets) and O's gt_boxes. RING_PATTERN (P)
  has no identity form: its render draws random phases and keeps one return per channel and azimuth bin.
Exit 1 on any failure.
"""
import argparse
import copy
import logging
import os
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
A = 'cfgs/da-ieee-access-analysis/item98/'
CFGS = {'O': A + 'iassd-x4-oracle-pb-pandar64.yaml',
        'C1': A + 'iassd-x4-global-fovcut-recount-pb-pandaset2nuscenes.yaml',
        'L': A + 'iassd-x4-latcount-pb-pandaset2nuscenes.yaml'}
# The CenterPoint cells' logged calibration (error_28041_c1PANDA.txt, error_31539_latcntP.txt).
CELLS = {
    'C1': dict(block='DATA_CONFIG', job=28041, src=100679, ref=24719, rate=(0.04, 3.12), below=46),
    'L': dict(block='DATA_CONFIG', job=31539, src=96513, ref=15377, rate=(0.08, 0.42), below=50),
}
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


def strided(n, k):
    return [int(i) for i in np.unique(np.linspace(0, n - 1, k).astype(int))]


def same_frame(a, b):
    return a['points'].shape == b['points'].shape and np.array_equal(a['points'], b['points']) and \
        np.array_equal(a['gt_boxes'], b['gt_boxes'])


def same_rows(a, b):
    """The two clouds hold the same rows, each as often (order ignored)."""
    if a.shape != b.shape:
        return False
    return np.array_equal(a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])])


def build(cfg, blk, logger):
    from pcdet.datasets import build_dataloader
    ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    return ds


def part_calibration(cfgs, frames, logger):
    import item98_lyft_calibration_check as lc
    for name in ('C1', 'L'):
        cell = CELLS[name]
        print('\n== calibration %s (%s; CenterPoint cell %d)' % (name, CFGS[name], cell['job']), flush=True)
        got = lc.on_the_fly(cfgs[name], cell, frames, logger)
        print('    source %.0f, reference %.0f points per frame; rate %.3f..%.3f, below 1 in %d bins; kept share %.4f' % (
            got['src'], got['ref'], got['rate'][0], got['rate'][1], got['below'], got['share']), flush=True)
        for ok, msg in lc.compare(got, cell):
            check(ok, '%s: %s (%d)' % (name, msg, cell['job']))


def part_identity(cfgs, frames, fov, logger):
    from easydict import EasyDict
    o, c1 = cfgs['O'], cfgs['C1']
    print('\n== identity (rule 8) on the x4 Pandar64 oracle\'s block', flush=True)
    ds_o = build(o, o.DATA_CONFIG, logger)
    idx = strided(len(ds_o), frames)
    cut = copy.deepcopy(o.DATA_CONFIG)
    cut.RING_FOV_CUT = EasyDict(LABEL_CACHE=c1.DATA_CONFIG.RING_FOV_CUT.LABEL_CACHE,
                                SPACING_DEG=c1.DATA_CONFIG.RING_FOV_CUT.SPACING_DEG, TARGET_FOV_DEG=list(fov))
    ds_c = build(o, cut, logger)
    bad = []
    for k in idx:
        np.random.seed(k); a = ds_o[k]
        np.random.seed(k); b = ds_c[k]
        if not same_frame(a, b):
            bad.append(k)
    check(not bad, 'identity (a): O + RING_FOV_CUT over %s deg = O on %d frames, points in order and gt_boxes exactly, '
          'augmentation and budget on (differ: %s)' % (list(fov), len(idx), bad[:8]))
    # (b) the density step with its target = its source
    hb = [p for p in c1.DATA_CONFIG.DATA_PROCESSOR if p['NAME'] == 'sample_points_hist_based'][0]
    off = copy.deepcopy(o.DATA_CONFIG)
    off.DATA_PROCESSOR = [p for p in off.DATA_PROCESSOR if p['NAME'] != 'sample_points']
    ins = copy.deepcopy(off)
    ins.DATA_PROCESSOR = [ins.DATA_PROCESSOR[0], copy.deepcopy(hb)] + list(ins.DATA_PROCESSOR[1:])
    ds_off, ds_ins = build(o, off, logger), build(o, ins, logger)
    src = np.linspace(1.0, 50.0, int(c1.DATA_CONFIG.HIST_DIST_BINS))
    ds_ins.data_processor.set_hist_dist(src, src.copy(), max_dist=float(c1.DATA_CONFIG.HIST_DIST_MAX_DIST))
    rate = ds_ins.data_processor.per_bin_sample_rate(hb)
    bad = []
    for k in idx:
        np.random.seed(k); a = ds_off[k]
        np.random.seed(k); b = ds_ins[k]
        if not (same_rows(a['points'], b['points']) and np.array_equal(a['gt_boxes'], b['gt_boxes'])):
            bad.append(k)
    check(np.all(rate >= 1.0) and not bad,
          'identity (b): O + sample_points_hist_based with target = source (rate %.3f..%.3f) keeps every point (as a set) '
          'and O\'s gt_boxes on %d frames, augmentation on, budget off (differ: %s)' % (rate.min(), rate.max(), len(idx),
                                                                                       bad[:8]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['calibration', 'identity'])
    ap.add_argument('--frames', type=int, default=1000)
    ap.add_argument('--identity_frames', type=int, default=40)
    ap.add_argument('--override', nargs='*', default=[], help='ROW=PATH: read that row from another file (wrong-input runs)')
    ap.add_argument('--identity_fov', nargs=2, type=float, default=[-90.0, 90.0],
                    help='RING_FOV_CUT\'s identity field of view; narrower only in wrong-input runs')
    a = ap.parse_args()
    for x in a.override:
        k, v = x.split('=', 1)
        assert k in CFGS, k
        CFGS[k] = v
    os.chdir(TOOLS)
    sys.path.insert(0, TOOLS)
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    logger = logging.getLogger('item98_p64cal'); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    cfgs = {k: cfg_from_yaml_file(v, EasyDict()) for k, v in CFGS.items()}
    for k, v in CFGS.items():
        print('%-2s %s' % (k, v))
    if 'calibration' in a.parts:
        part_calibration(cfgs, a.frames, logger)
    if 'identity' in a.parts:
        part_identity(cfgs, a.identity_frames, a.identity_fov, logger)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall item-98 Pandar64 calibration checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
