"""Item 98's x4 Pandar64 rows (phase 3): config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU, seconds; from
ST3D/tools inside the container:  python analysis/item98_pandar64_rows_checks.py [--census_dir DIR] [--override ROW=PATH ...]

Rows (this session's user, 2026-12-06 ~11:50 JST: a target's P / L / C1 go in once its oracle passes its gate, seed 666,
1 GPU x 6; the Pandar64 oracle 38487's gate is rule A over 360 deg against 76.67 / 64.26):
  P   item98/iassd-x4-ringpattern-pb-pandaset2nuscenes.yaml          CenterPoint P 28034; rule PB P 30445
  C1  item98/iassd-x4-global-fovcut-recount-pb-pandaset2nuscenes.yaml CenterPoint C1 28041; rule PB C1 30447
  L   item98/iassd-x4-latcount-pb-pandaset2nuscenes.yaml             CenterPoint L 31539 (on C1 28041)
  O   item98/iassd-x4-oracle-pb-pandar64.yaml (38487); CenterPoint O 26389 (centerpoint-pandaset-spin2flash, scored on
      Pandar64 val by 31983 with centerpoint-pandaset-spin2spin)
  scoring  item98/iassd-x4-pb-evalonly-on-pandar64.yaml               the rows on Pandar64 val (the oracle's config)

Q1. P and C1 = rule PB's x1 row except NPOINT_LIST (and the training budget if the census moved it); L = the x4 C1 except
    exactly CenterPoint's L keys (31539 against 28041: HIST_DIST_REFERENCE_CFG, HIST_DIST_IN_GRID) and the training budget;
    HIST_DIST_IN_GRID True on both detectors.
Q2. MODEL, OPTIMIZATION, CLASS_NAMES, ONTOLOGY = the x4 Pandar64 oracle's (38487), so O - row changes the data only; the x4
    NPOINT_LIST.
Q3. Training block = the CenterPoint cell's resolved block except DATA_PROCESSOR, the IA-SSD-only
    HIST_DIST_BEFORE_POINT_BUDGET (C1, L; True) and, for L, the reference (IA-SSD's lattice row, see Q5); both logs (the
    cell's and rule PB's x1 row's) show train.py on their config at seed 666.
Q4. Training block = the oracle's except the factor's keys and MAX_SWEEPS: P RING_PATTERN; C1 RING_FOV_CUT and the HIST_DIST_*
    calibration keys; L those plus the two L keys. The oracle sets MAX_SWEEPS 1, the rows leave it unset, and the loader reads
    `get('MAX_SWEEPS', 1) or 1` (pandaset_dataset.py), so both load one scan; CenterPoint O and its cells differ the same way.
    Processors: P mask -> sample_points -> drop_empty_gt_boxes -> shuffle; C1 / L mask -> sample_points_hist_based ->
    sample_points -> drop_empty_gt_boxes -> shuffle; mask / shuffle as the oracle's and the cell's; MIN_HIST_BIN_FRACTION as
    the cell's.
Q5. L's reference (rule PB's P, 30445's config): its training block = CenterPoint's reference (28034's) block except
    DATA_PROCESSOR, = the x4 P row's training block except the budget; with the budget removed its processor drops no point
    after the range mask; the same POINT_CLOUD_RANGE on the three.
Q6. DATA_CONFIG_TAR = nuScenes (the calibration target of C1, as 28041 / 30447), the x1 rows' block, = CenterPoint's but the
    processor, budget 28,672 (= its census, rule PB), calibration split default (train).
Q7. The scoring config = the x4 Pandar64 oracle's config, resolved key for key: Pandar64 val (PandasetDataset, LIDAR_DEVICE 0,
    test split val, EVAL_FOV_FILTER False), budget 114,688; every row's MODEL = the scoring config's; its eval block =
    CenterPoint's Pandar64 scoring block (31983) except the processor and the two inactive cone keys.
B.  Every training budget = rule PB's value from the census JSON of THAT file (DATA_CONFIG, TRAIN split, training mode); no
    sample_points_by_voxels step; no file says BUDGET PENDING; epochs 115 = the cell's.
Exit 1 on any failure.
"""
import argparse
import json
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item97_checks as c  # noqa: E402  (load / plain / diff_keys / budget)
from item98_phase2_checks import steps, step, no_budget  # noqa: E402
from item98_kitti_rows_checks import Checks, log_lines  # noqa: E402

P = 'cfgs/da-ieee-access-pointrcnn/'
D = 'cfgs/da-ieee-access/'
I98 = 'cfgs/da-ieee-access-analysis/item98/'
O = I98 + 'iassd-x4-oracle-pb-pandar64.yaml'
E = I98 + 'iassd-x4-pb-evalonly-on-pandar64.yaml'
CP_O, CP_E = D + 'centerpoint-pandaset-spin2flash.yaml', D + 'centerpoint-pandaset-spin2spin.yaml'
P_PB, C1_PB = P + 'iassd-ringpattern-pb-pandaset2nuscenes.yaml', P + 'iassd-global-fovcut-recount-pb-pandaset2nuscenes.yaml'
ROWS = {  # row: (config, CenterPoint cell config, cell job, rule PB x1 config or None, its job)
    'P': (I98 + 'iassd-x4-ringpattern-pb-pandaset2nuscenes.yaml', D + 'centerpoint-ringpattern-pandaset2nuscenes.yaml', 28034,
          P_PB, 30445),
    'C1': (I98 + 'iassd-x4-global-fovcut-recount-pb-pandaset2nuscenes.yaml',
           D + 'centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml', 28041, C1_PB, 30447),
    'L': (I98 + 'iassd-x4-latcount-pb-pandaset2nuscenes.yaml',
          D + 'centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml', 31539, None, None),
}
NP = [[16384], [4096], [2048], [1024], [-1], [1024]]
NPK = 'MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST'
L_KEYS = ['HIST_DIST_IN_GRID', 'HIST_DIST_REFERENCE_CFG']
CAL_KEYS = ['HIST_DIST_BEFORE_POINT_BUDGET', 'HIST_DIST_BINS', 'HIST_DIST_FRAMES', 'HIST_DIST_MAX_DIST', 'HIST_DIST_ON_THE_FLY']
FACTOR = {'P': ['RING_PATTERN'], 'C1': sorted(CAL_KEYS + ['RING_FOV_CUT']), 'L': sorted(CAL_KEYS + L_KEYS + ['RING_FOV_CUT'])}
TRAIN_P = ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']
TRAIN_C = ['mask_points_and_boxes_outside_range', 'sample_points_hist_based', 'sample_points', 'drop_empty_gt_boxes',
           'shuffle_points']
EPOCHS = 115
TAR_BUDGET = 28672
EVAL_BUDGET = 114688
CENSUS_DIR = '/home/koyama/data/item98/phase4_pandaset_cpu/census'


def strip(block):
    b = dict(block)
    b.pop('_BASE_CONFIG_', None)
    return b


def budget(block):
    """c.budget, or a note when the block has no single sample_points step (a wrong input must fail a check, not crash)."""
    n = sum(1 for x in block.get('DATA_PROCESSOR', []) if x['NAME'] == 'sample_points')
    return c.budget(block) if n == 1 else 'no single sample_points step (%d)' % n


def keys_but(a, b, ignore):
    return [k for k in c.diff_keys(strip(a), strip(b)) if k not in ignore]


def census_json(cdir, cfg_file, block):
    path = os.path.join(cdir, '%s__%s__train.json' % (Path(cfg_file).stem, block))
    return (json.load(open(path)) if os.path.exists(path) else None), path


def budget_check(chk, cdir, name, census_cfg, block, blk, training):
    js, path = census_json(cdir, census_cfg, block)
    if js is None:
        chk(False, 'B: %s %s census %s missing' % (name, block, path))
        return
    pb = js['summary']['pb_budget']
    chk(js['cfg_file'] == census_cfg and js['block'] == block and js['split'] == 'train' and js['pb_value']
        and js['built'].startswith('training mode' if training else 'evaluation mode')
        and budget(blk) == {'train': pb, 'test': pb} and 'sample_points_by_voxels' not in steps(blk),
        'B: %s %s budget %s = rule PB %d (P99 %.0f, median %.0f of %d frames, %s)' % (
            name, block, budget(blk), pb, js['summary']['n_in']['p99'], js['summary']['n_in']['median'],
            js['summary']['frames'], Path(path).name))


def logged(job):
    """(train.py cfg_file, seed) of a training job's log, or (None, None)."""
    import re
    lines = log_lines(job)
    if lines is None:
        return None, None
    cfg = seed = None
    for line in lines[:3000]:
        m = re.search(r'train\.py \d+ +INFO\] +cfg_file +(\S+)', line)
        if m and cfg is None:
            cfg = m.group(1)
        m = re.search(r'train\.py \d+ +INFO\] +seed +(\S+)', line)
        if m and seed is None:
            seed = m.group(1)
    return cfg, seed


def check_row(name, row_file, cdir=CENSUS_DIR, census_cfg=None, chk=None, logs=True):
    """Every check of one row; returns the failures. `census_cfg` names the file whose census sets the budget (default the
    row file itself)."""
    chk = chk or Checks()
    cfg_file, cp_file, job, pb_file, pb_job = ROWS[name]
    census_cfg = census_cfg or cfg_file
    print('\n== Pandar64 %s (%s; CenterPoint cell %d)' % (name, row_file, job), flush=True)
    r, o, cp, cpo = (c.plain(c.load(f)) for f in (row_file, O, cp_file, CP_O))
    tb = r.DATA_CONFIG
    # Q1
    if pb_file is not None:
        pb = c.plain(c.load(pb_file))
        k = c.diff_keys(r, pb)
        moved = budget(tb) != budget(pb.DATA_CONFIG)
        want = sorted([NPK] + (['DATA_CONFIG.DATA_PROCESSOR'] if moved else []))
        chk(k == want and no_budget(tb) == no_budget(pb.DATA_CONFIG),
            'Q1: x4 %s = rule PB %s (%d) except %s (budget %s -> %s)' % (name, Path(pb_file).stem, pb_job, ', '.join(k),
                                                                        budget(pb.DATA_CONFIG), budget(tb)))
    else:
        c1 = c.plain(c.load(ROWS['C1'][0]))
        cpc1 = c.plain(c.load(ROWS['C1'][1]))
        k = c.diff_keys(r, c1)
        want = sorted(['DATA_CONFIG.%s' % x for x in L_KEYS + ['DATA_PROCESSOR']])
        chk(set(k) <= set(want) and set(k) >= {'DATA_CONFIG.%s' % x for x in L_KEYS}
            and no_budget(tb) == no_budget(c1.DATA_CONFIG), 'Q1: x4 L = x4 C1 except %s' % ', '.join(k))
        kc = c.diff_keys(cp, cpc1)
        chk(kc == ['DATA_CONFIG.%s' % x for x in L_KEYS], 'Q1: CenterPoint L 31539 = its C1 28041 + %s' % ', '.join(kc))
        chk(tb.get('HIST_DIST_IN_GRID') is True and cp.DATA_CONFIG.get('HIST_DIST_IN_GRID') is True,
            'Q1: HIST_DIST_IN_GRID True on both detectors')
    # Q2
    for key in ('MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
        chk(r.get(key) == o.get(key), 'Q2: %s = the x4 Pandar64 oracle\'s (38487)' % key)
    chk(list(r.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == NP, 'Q2: NPOINT_LIST x4 %s' % list(
        r.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST))
    # Q3
    ign = ['DATA_PROCESSOR'] + (['HIST_DIST_BEFORE_POINT_BUDGET'] if name != 'P' else []) + \
        (['HIST_DIST_REFERENCE_CFG'] if name == 'L' else [])
    k = keys_but(tb, cp.DATA_CONFIG, ign)
    chk(not k and 'DATA_CONFIGS' not in r and 'DATA_CONFIGS' not in cp,
        'Q3: training block = CenterPoint %s\'s except %s (other differences: %s)' % (name, ', '.join(ign), ', '.join(k)))
    if name != 'P':
        chk(tb.get('HIST_DIST_BEFORE_POINT_BUDGET') is True, 'Q3: HIST_DIST_BEFORE_POINT_BUDGET True (budget after thinning)')
    if logs:
        for j, f in ((job, cp_file), (pb_job, pb_file)):
            if j is None:
                continue
            lc, seed = logged(j)
            chk(lc == f and seed == '666', 'Q3: %d\'s log: train.py on %s, seed %s' % (j, lc, seed))
    # Q4
    k = keys_but(tb, o.DATA_CONFIG, ['DATA_PROCESSOR'])
    chk(sorted(k) == sorted(FACTOR[name] + ['MAX_SWEEPS']), 'Q4: training block = the oracle\'s + %s' % ', '.join(k))
    kcp = keys_but(cp.DATA_CONFIG, cpo.DATA_CONFIG, ['DATA_PROCESSOR'])
    want_cp = [x for x in FACTOR[name] + ['MAX_SWEEPS'] if x != 'HIST_DIST_BEFORE_POINT_BUDGET']
    chk(o.DATA_CONFIG.get('MAX_SWEEPS') == 1 and cpo.DATA_CONFIG.get('MAX_SWEEPS') == 1 and 'MAX_SWEEPS' not in tb
        and 'MAX_SWEEPS' not in cp.DATA_CONFIG and sorted(kcp) == sorted(want_cp),
        'Q4: MAX_SWEEPS: oracle %s, CenterPoint O %s, row %s, cell %s (loader default 1); CenterPoint cell = its O + %s' % (
            o.DATA_CONFIG.get('MAX_SWEEPS'), cpo.DATA_CONFIG.get('MAX_SWEEPS'), tb.get('MAX_SWEEPS', 'unset'),
            cp.DATA_CONFIG.get('MAX_SWEEPS', 'unset'), ', '.join(kcp)))
    chk(steps(tb) == (TRAIN_P if name == 'P' else TRAIN_C), 'Q4: steps %s' % steps(tb))
    for s in ('mask_points_and_boxes_outside_range', 'shuffle_points'):
        chk(step(tb, s) == step(o.DATA_CONFIG, s) == step(cp.DATA_CONFIG, s), 'Q4: %s as the oracle\'s and CenterPoint\'s' % s)
    chk(step(tb, 'drop_empty_gt_boxes') == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}, 'Q4: recount MIN_POINTS 1')
    if name != 'P':
        chk(step(tb, 'sample_points_hist_based') == step(cp.DATA_CONFIG, 'sample_points_hist_based'),
            'Q4: thinning %s as CenterPoint\'s' % step(tb, 'sample_points_hist_based'))
    # Q5
    if name == 'L':
        ref = c.plain(c.load(tb.HIST_DIST_REFERENCE_CFG))
        cref = c.plain(c.load(cp.DATA_CONFIG.HIST_DIST_REFERENCE_CFG))
        chk(tb.HIST_DIST_REFERENCE_CFG == P_PB and cp.DATA_CONFIG.HIST_DIST_REFERENCE_CFG == ROWS['P'][1],
            'Q5: references %s (IA-SSD) / %s (CenterPoint)' % (tb.HIST_DIST_REFERENCE_CFG, cp.DATA_CONFIG.HIST_DIST_REFERENCE_CFG))
        rb = ref.DATA_CONFIG
        k = keys_but(rb, cref.DATA_CONFIG, ['DATA_PROCESSOR'])
        chk(not k, 'Q5: reference block = CenterPoint\'s reference block except DATA_PROCESSOR (other: %s)' % ', '.join(k))
        prow = c.plain(c.load(ROWS['P'][0])).DATA_CONFIG
        k = keys_but(rb, prow, [])
        chk(k in ([], ['DATA_PROCESSOR']) and no_budget(rb) == no_budget(prow),
            'Q5: reference block = the x4 P row\'s training block except the budget (%s vs %s)' % (budget(rb), budget(prow)))
        kept = [s for s in steps(rb) if s != 'sample_points']
        chk(kept == ['mask_points_and_boxes_outside_range', 'drop_empty_gt_boxes', 'shuffle_points'] and
            [s for s in steps(cref.DATA_CONFIG) if s != 'transform_points_to_voxels'] ==
            ['mask_points_and_boxes_outside_range', 'shuffle_points'],
            'Q5: budget removed, the reference drops no point after the mask (IA-SSD %s; CenterPoint %s)' % (
                kept, steps(cref.DATA_CONFIG)))
        chk(list(rb.POINT_CLOUD_RANGE) == list(tb.POINT_CLOUD_RANGE) == list(cref.DATA_CONFIG.POINT_CLOUD_RANGE),
            'Q5: POINT_CLOUD_RANGE %s on all three' % list(tb.POINT_CLOUD_RANGE))
    # Q6
    tar = r.DATA_CONFIG_TAR
    x1 = c.plain(c.load(pb_file if pb_file else C1_PB))
    k = keys_but(tar, cp.DATA_CONFIG_TAR, ['DATA_PROCESSOR'])
    chk(tar.DATASET == 'NuScenesDataset' and tar == x1.DATA_CONFIG_TAR and not k and
        budget(tar) == {'train': TAR_BUDGET, 'test': TAR_BUDGET} and not tar.get('HIST_DIST_TARGET_SPLIT', None),
        'Q6: DATA_CONFIG_TAR nuScenes (%s) = the x1 row\'s = CenterPoint %s\'s but the processor (other: %s), budget %s, '
        'calibration split default (train)' % (tar.DATASET, name, ', '.join(k), budget(tar)))
    # B
    budget_check(chk, cdir, 'Pandar64 %s' % name, census_cfg, 'DATA_CONFIG', tb, True)
    chk(r.OPTIMIZATION.NUM_EPOCHS == cp.OPTIMIZATION.NUM_EPOCHS == EPOCHS,
        'B: epochs %d (CenterPoint %d)' % (r.OPTIMIZATION.NUM_EPOCHS, cp.OPTIMIZATION.NUM_EPOCHS))
    chk('BUDGET PENDING' not in Path(row_file if os.path.isabs(row_file) else TOOLS / row_file).read_text(),
        'B: %s has no BUDGET PENDING marker' % Path(row_file).name)
    return chk.fails


def check_scoring(chk, cdir=CENSUS_DIR):
    print('\n== Pandar64 nuScenes eval block and the scoring config', flush=True)
    rows = {n: c.plain(c.load(f[0])) for n, f in ROWS.items()}
    budget_check(chk, cdir, 'Pandar64 P', ROWS['P'][0], 'DATA_CONFIG_TAR', rows['P'].DATA_CONFIG_TAR, False)
    ev, o, cpe = c.plain(c.load(E)), c.plain(c.load(O)), c.plain(c.load(CP_E))
    k = c.diff_keys(ev, o)
    chk(k == [], 'Q7: scoring config = the x4 Pandar64 oracle\'s config (differences: %s)' % ', '.join(k))
    t = ev.DATA_CONFIG_TAR
    chk((t.DATASET, t.LIDAR_DEVICE, t.DATA_SPLIT['test'], bool(t.get('EVAL_FOV_FILTER', False))) ==
        ('PandasetDataset', 0, 'val', False) and budget(t) == {'train': EVAL_BUDGET, 'test': EVAL_BUDGET},
        'Q7: scoring block %s LIDAR_DEVICE %s, %s split, cone filter %s, budget %s' % (
            t.DATASET, t.LIDAR_DEVICE, t.DATA_SPLIT['test'], t.get('EVAL_FOV_FILTER', False), budget(t)))
    chk(all(rows[n].MODEL == ev.MODEL for n in rows), 'Q7: every row\'s MODEL = the scoring config\'s')
    k = keys_but(t, cpe.DATA_CONFIG_TAR, ['DATA_PROCESSOR', 'EVAL_FOV_DEGREE', 'EVAL_FOV_HEADING'])
    chk(not k and not cpe.DATA_CONFIG_TAR.get('EVAL_FOV_FILTER', False),
        'Q7: scoring block = CenterPoint\'s Pandar64 scoring block (31983, spin2spin) except the processor and the inactive '
        'cone keys (other: %s)' % ', '.join(k))
    return chk.fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--census_dir', default=CENSUS_DIR)
    ap.add_argument('--override', nargs='*', default=[], help='ROW=PATH: check that file as the row, its budget against the '
                    'real row\'s census (wrong-input runs only: the run must then fail)')
    a = ap.parse_args(argv)
    over = dict(x.split('=', 1) for x in a.override)
    assert set(over) <= set(ROWS), over
    os.chdir(TOOLS)
    chk = Checks()
    for name, f in ROWS.items():
        check_row(name, over.get(name, f[0]), a.census_dir, census_cfg=f[0], chk=chk)
    check_scoring(chk, a.census_dir)
    print('\n%d check(s) failed' % len(chk.fails) if chk.fails else '\nall item-98 Pandar64 row config checks passed')
    return 1 if chk.fails else 0


if __name__ == '__main__':
    sys.exit(main())
