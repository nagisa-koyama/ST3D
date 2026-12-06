"""Item 98's x4 Lyft density rows: the density calibration each row trains with, against the CenterPoint cell it twins
(experiments_md 20261003_05 §5 item 98; ANALYSIS; CPU, a few minutes). From ST3D/tools inside the container:

    python analysis/item98_lyft_calibration_check.py [--frames 1000] [--rows L40_C1 L40_L L64_C1]

- Lyft-40 C1 / L (HIST_DIST_ON_THE_FLY): the training block is built in training mode and calibrated exactly as train.py
  does it (calibration_target_config of DATA_CONFIG_TAR, calibration_reference, link_point_calibration with
  HIST_DIST_FRAMES, HIST_DIST_BEFORE_POINT_BUDGET and HIST_DIST_IN_GRID), after np.random.seed(666), the rows' seed. The
  source and reference points per frame, the rate range and the bins below 1 are compared with the lines the CenterPoint
  cell logged (C1 30313, L 32273): points per frame within 1 %, range ends within 0.02 (the log prints two decimals), bins
  below 1 within 1. Tolerances, not equality, as item 92's procedure check 2: the augmentation draws differ.
- Lyft-64 C1 (fixed files): the rate the row's processor computes from the two files, against 31977's header (expected
  kept share 0.232, in-range points per frame 105,046 -> 24,719, 48 of 50 bins below 1): share within 0.005, bins equal.
Exit 1 on any failure.
"""
import argparse
import logging
import os
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = 'cfgs/da-ieee-access-analysis/item98/'
# The CenterPoint cells' logged calibration (error_30313_lyft40C1.txt, error_32273_l40L.txt; 31977's config header).
CELLS = {
    'L40_C1': dict(cfg=A + 'iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml', block='LYFT_40BEAM', job=30313,
                   src=62069, ref=24719, rate=(0.06, 2.63), below=47),
    'L40_L': dict(cfg=A + 'iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml', block='LYFT_40BEAM', job=32273,
                  src=57842, ref=14346, rate=(0.15, 1.00), below=49),
    'L64_C1': dict(cfg=A + 'iassd-x4-global-recount-pb-lyft64.yaml', block='DATA_CONFIG', job=31977,
                   share=0.232, below=48, src=105046, ref=24719),
}
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


def compare(got, cell, rel=0.01, rate_tol=0.02, below_tol=1):
    """[(ok, message)] for a measured calibration `got` (src, ref, rate=(lo, hi), below) against a cell's logged one."""
    out = []
    for k in ('src', 'ref'):
        out.append((abs(got[k] - cell[k]) <= rel * cell[k], '%s points per frame %.0f against %d logged (within %.0f %%)'
                    % (k, got[k], cell[k], 100 * rel)))
    out.append((all(abs(g - w) <= rate_tol for g, w in zip(got['rate'], cell['rate'])),
                'rate %.3f..%.3f against %.2f..%.2f logged (within %.2f)' % (got['rate'] + cell['rate'] + (rate_tol,))))
    out.append((abs(got['below'] - cell['below']) <= below_tol, 'bins below 1: %d against %d logged' % (got['below'],
                                                                                                     cell['below'])))
    return out


def kept_share(src, rate):
    """Expected kept fraction of a per-bin thinning: a rate above 1 keeps every point (rand() < rate)."""
    src = np.asarray(src, dtype=np.float64)
    return float((src * np.minimum(np.asarray(rate, dtype=np.float64), 1.0)).sum() / src.sum())


def on_the_fly(cfg, cell, frames, logger):
    from pcdet.datasets import build_dataloader
    from pcdet.datasets import point_calibration as pcal
    blk = cfg.DATA_CONFIGS[cell['block']] if cell['block'] != 'DATA_CONFIG' else cfg.DATA_CONFIG
    np.random.seed(666)
    ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    tcfg, split = pcal.calibration_target_config(cfg.DATA_CONFIG_TAR)
    tds, _, _ = build_dataloader(dataset_cfg=tcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                 logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY', None))
    reference, pc_range = pcal.calibration_reference(blk, ds, tds, logger=logger)
    src, ref = pcal.link_point_calibration(ds, reference, num_frames=frames, num_bins=blk.get('HIST_DIST_BINS', 50),
                                           max_dist=blk.get('HIST_DIST_MAX_DIST', 75.0), logger=logger,
                                           skip_point_budget=blk.get('HIST_DIST_BEFORE_POINT_BUDGET', False),
                                           pc_range=pc_range)
    rate = ds.data_processor.per_bin_sample_rate()
    print('    target view %s split; reference %s; in grid %s; budget removed while measuring %s' % (
        split, blk.get('HIST_DIST_REFERENCE_CFG', 'the target view'), pc_range is not None,
        blk.get('HIST_DIST_BEFORE_POINT_BUDGET', False)))
    return dict(src=float(np.sum(src)), ref=float(np.sum(ref)), rate=(float(rate.min()), float(rate.max())),
                below=int((rate < 1).sum()), share=kept_share(src, rate))


def fixed_files(cfg, cell, logger):
    from pcdet.datasets import build_dataloader
    ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                workers=0, logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    proc = ds.data_processor
    hb = [p for p in cfg.DATA_CONFIG.DATA_PROCESSOR if p['NAME'] == 'sample_points_hist_based'][0]
    rate = proc.per_bin_sample_rate(hb)
    src = proc.hist_dist_src
    return dict(rate=(float(rate.min()), float(rate.max())), below=int((rate < 1).sum()), share=kept_share(src, rate),
                bins=len(rate), max_dist=proc.hist_max_dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=1000)
    ap.add_argument('--rows', nargs='+', default=list(CELLS))
    a = ap.parse_args()
    os.chdir(TOOLS)
    sys.path.insert(0, TOOLS)
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    logger = logging.getLogger('item98_cal'); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    for name in a.rows:
        cell = CELLS[name]
        cfg = cfg_from_yaml_file(cell['cfg'], EasyDict())
        print('\n== %s (%s; CenterPoint cell %d)' % (name, cell['cfg'], cell['job']), flush=True)
        if name == 'L64_C1':
            got = fixed_files(cfg, cell, logger)
            print('    %d bins to %.0f m, rate %.3f..%.3f, expected kept share %.4f' % (got['bins'], got['max_dist'],
                                                                                    got['rate'][0], got['rate'][1],
                                                                                    got['share']))
            check(abs(got['share'] - cell['share']) <= 0.005, 'kept share %.4f against %.3f in 31977\'s header (%d -> %d)'
                  % (got['share'], cell['share'], cell['src'], cell['ref']))
            check(got['below'] == cell['below'] and got['bins'] == 50 and got['max_dist'] == 75.0,
                  'bins below 1: %d of %d against %d of 50' % (got['below'], got['bins'], cell['below']))
            continue
        got = on_the_fly(cfg, cell, a.frames, logger)
        print('    source %.0f, reference %.0f points per frame; rate %.3f..%.3f, below 1 in %d bins; kept share %.4f' % (
            got['src'], got['ref'], got['rate'][0], got['rate'][1], got['below'], got['share']))
        for ok, msg in compare(got, cell):
            check(ok, msg)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall item-98 Lyft calibration checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
