"""Item 98's x4 rows WITHOUT a rule-PB parent: config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU, seconds;
from ST3D/tools inside the container:  python analysis/item98_phase2_checks.py [--census_dir DIR]

Rows (this session's user, 2026-12-06: phase 2's oracles and Waymo's P / L / C1 at seed 666, 1 GPU x 6):
  Waymo L   item98/iassd-x4-latcount-pb-waymo2nuscenes.yaml   data parent item98/iassd-latcount-waymo2nuscenes.yaml
  Lyft-40 O item98/iassd-x4-oracle-pb-lyft40.yaml             CenterPoint O_L40 31978
  Lyft-64 O item98/iassd-x4-oracle-pb-lyft64.yaml             CenterPoint O_L64 31976
  Pandar64 O item98/iassd-x4-oracle-pb-pandar64.yaml          CenterPoint 26389 (scored by spin2spin)
  PandarGT O item98/iassd-x4-oracle-pb-pandargt.yaml          CenterPoint 29328 (scored by 29329, flash2flash)

Waymo L:
  L1. The data parent = IA-SSD's x1 C1 (iassd-global-toponly-recount-waymo2nuscenes) plus exactly CenterPoint's L change:
      the parent's differences from its C1 are the keys CenterPoint L (31823) adds to its C1 (27850), with the same values
      except the reference, which names IA-SSD's lattice arm instead of CenterPoint's.
  L2. The x4 row = rule PB's C1 (iassd-global-toponly-recount-pb-waymo2nuscenes, 30415) except those two keys, the training
      block's budget and NPOINT_LIST; it equals item 98's x4 C1 row (38483) except the two keys and the budget; its
      training block equals the data parent's (on which the census ran) except the budget.
  L3. The reference's training block is the data of item 98's x4 P row (38482), and its POINT_CLOUD_RANGE is the row's.
Oracles:
  O1. Each data block equals the CenterPoint cell's (training block from the training config, eval block from the scoring
      config) except DATA_PROCESSOR (EVAL_FOV_DEGREE / _HEADING may differ only where EVAL_FOV_FILTER is off on both, where
      they are inert); the same block names; the eval block's test split is val; CLASS_NAMES and ONTOLOGY are the cell's.
  O2. Processor: the training block mask -> sample_points -> drop_empty_gt_boxes (MIN_POINTS 1) -> shuffle_points, the eval
      block mask -> sample_points -> shuffle_points, the mask and shuffle steps as the cell's.
  O3. MODEL = the x4 Waymo oracle's (38380) except mean_size, which equals the training block's label means (MEANS below,
      read from job 38485's log; Pandar64's from job 28124).
  O4. OPTIMIZATION = the IA-SSD family's for the dataset except NUM_EPOCHS, which is the CenterPoint cell's.
All rows:
  B.  Every budget (train and test keys) is rule PB's value from the census JSON of THAT block (TRAIN split, the right mode,
      the right file or data parent); no sample_points_by_voxels step; no file says BUDGET PENDING or MEAN_SIZE PENDING.
Exit 1 on any failure.
"""
import argparse
import json
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item97_checks as c  # noqa: E402  (load / plain / diff_keys / budget / check / FAILS)

P = 'cfgs/da-ieee-access-pointrcnn/'
D = 'cfgs/da-ieee-access/'
A = 'cfgs/da-ieee-access-analysis/'
I98 = A + 'item98/'
NP = 'MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST'
X4_LIST = [[16384], [4096], [2048], [1024], [-1], [1024]]
ORACLE = I98 + 'iassd-x4-sourceonly-pb-waymo2nuscenes.yaml'
MS = 'POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size'
CENSUS_DIR = '/home/koyama/data/item98/phase2_cpu/census'

L_ROW = I98 + 'iassd-x4-latcount-pb-waymo2nuscenes.yaml'
L_PARENT = I98 + 'iassd-latcount-waymo2nuscenes.yaml'
C1_X1 = P + 'iassd-global-toponly-recount-waymo2nuscenes.yaml'
C1_PB = P + 'iassd-global-toponly-recount-pb-waymo2nuscenes.yaml'
C1_X4 = I98 + 'iassd-x4-global-toponly-recount-pb-waymo2nuscenes.yaml'
P_X4 = I98 + 'iassd-x4-ringpattern-pb-waymo2nuscenes.yaml'
CP_L, CP_C1 = D + 'centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml', D + 'centerpoint-global-toponly-recount-waymo2nuscenes.yaml'
L_KEYS = ['DATA_CONFIG.HIST_DIST_IN_GRID', 'DATA_CONFIG.HIST_DIST_REFERENCE_CFG']

# Training-block label means (analysis/lyft_source_mean_sizes.py / pandaset_source_mean_sizes.py, job 38485's log;
# Pandar64: job 28124, 20261011_07). Rounded to 0.01 as the family's.
MEANS = {
    'lyft40': [[4.75, 1.92, 1.71], [0.78, 0.75, 1.75], [1.77, 0.61, 1.42]],
    'lyft64': [[4.77, 1.95, 1.77], [0.90, 0.86, 1.82], [1.77, 0.68, 1.60]],
    'pandar64': [[4.51, 1.92, 1.69], [0.85, 0.82, 1.80], [2.14, 0.71, 1.42]],
    'pandargt': [[4.51, 1.92, 1.69], [0.85, 0.82, 1.81], [2.14, 0.70, 1.40]],
}
ORACLES = [  # key, row, training block name, CenterPoint training config, CenterPoint scoring config, family config, epochs
    ('lyft40', I98 + 'iassd-x4-oracle-pb-lyft40.yaml', 'LYFT_40BEAM',
     A + 'factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml', None, P + 'iassd-sourceonly-lyft2nuscenes.yaml', 30),
    ('lyft64', I98 + 'iassd-x4-oracle-pb-lyft64.yaml', 'DATA_CONFIG',
     A + 'factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml', None, P + 'iassd-sourceonly-lyft2nuscenes.yaml', 30),
    ('pandar64', I98 + 'iassd-x4-oracle-pb-pandar64.yaml', 'DATA_CONFIG', D + 'centerpoint-pandaset-spin2flash.yaml',
     D + 'centerpoint-pandaset-spin2spin.yaml', P + 'iassd-sourceonly-pandaset.yaml', 115),
    ('pandargt', I98 + 'iassd-x4-oracle-pb-pandargt.yaml', 'DATA_CONFIG',
     'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', D + 'centerpoint-pandaset-flash2flash.yaml',
     P + 'iassd-sourceonly-pandaset.yaml', 115),
]
TRAIN_STEPS = ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']
EVAL_STEPS = ['mask_points_and_boxes_outside_range', 'sample_points', 'shuffle_points']


def steps(block):
    return [s['NAME'] for s in block.DATA_PROCESSOR]


def step(block, name):
    found = [s for s in block.DATA_PROCESSOR if s['NAME'] == name]
    return found[0] if len(found) == 1 else None


def no_budget(block):
    """The processor with every sample_points NUM_POINTS masked, for 'equal except the budget'."""
    return [dict(s, NUM_POINTS='*') if s['NAME'] == 'sample_points' else dict(s) for s in block.DATA_PROCESSOR]


def blocks(cfg):
    out = {}
    if 'DATA_CONFIG' in cfg:
        out['DATA_CONFIG'] = cfg.DATA_CONFIG
    for k, v in cfg.get('DATA_CONFIGS', {}).items():
        out[k] = v
    return out


def census(cdir, cfg_file, block, split='train'):
    path = os.path.join(cdir, '%s__%s__%s.json' % (Path(cfg_file).stem, block, split))
    if not os.path.exists(path):
        return None, path
    with open(path) as f:
        return json.load(f), path


def check_budget(cdir, name, cfg_file, census_cfg, blk_name, blk, training):
    js, path = census(cdir, census_cfg, blk_name)
    if js is None:
        c.check(False, 'B: %s %s census %s missing' % (name, blk_name, path))
        return
    mode_ok = js['built'].startswith('training mode' if training else 'evaluation mode')
    pb = js['summary']['pb_budget']
    c.check(js['cfg_file'] == census_cfg and js['block'] == blk_name and js['split'] == 'train' and js['pb_value'] and mode_ok,
            'B: %s %s census is %s / %s / %s split, %s' % (name, blk_name, js['cfg_file'], js['block'], js['split'],
                                                           js['built'][:60]))
    c.check(c.budget(blk) == {'train': pb, 'test': pb} and 'sample_points_by_voxels' not in steps(blk),
            'B: %s %s budget %s = rule PB %d (P99 %.0f of %d frames, %s)' % (
                name, blk_name, c.budget(blk), pb, js['summary']['n_in']['p99'], js['summary']['frames'], Path(path).name))


def check_l(cdir, oracle):
    print('\n== Waymo L', flush=True)
    row, parent, c1x1, c1pb, c1x4 = (c.plain(c.load(f)) for f in (L_ROW, L_PARENT, C1_X1, C1_PB, C1_X4))
    cpl, cpc1 = c.plain(c.load(CP_L)), c.plain(c.load(CP_C1))
    k_cp = c.diff_keys(cpl, cpc1)
    c.check(k_cp == L_KEYS, 'L1: CenterPoint L 31823 = its C1 27850 + %s' % ', '.join(k_cp))
    k = c.diff_keys(parent, c1x1)
    c.check(k == L_KEYS, 'L1: data parent = IA-SSD x1 C1 + %s' % ', '.join(k))
    c.check(parent.DATA_CONFIG.HIST_DIST_IN_GRID is True and cpl.DATA_CONFIG.HIST_DIST_IN_GRID is True,
            'L1: HIST_DIST_IN_GRID True on both detectors')
    c.check(parent.DATA_CONFIG.HIST_DIST_REFERENCE_CFG == P + 'iassd-ringpattern-pb-waymo2nuscenes.yaml',
            'L1: reference = IA-SSD lattice arm %s (CenterPoint: %s)' % (parent.DATA_CONFIG.HIST_DIST_REFERENCE_CFG,
                                                                         cpl.DATA_CONFIG.HIST_DIST_REFERENCE_CFG))
    k = c.diff_keys(row, c1pb)
    want = sorted(L_KEYS + ['DATA_CONFIG.DATA_PROCESSOR', NP])
    c.check(k == want, 'L2: x4 L = rule PB C1 (30415) except %s' % ', '.join(k))
    c.check(no_budget(row.DATA_CONFIG) == no_budget(c1pb.DATA_CONFIG), 'L2: training processor = C1 PB\'s except the budget')
    k = c.diff_keys(row, c1x4)
    c.check(k == sorted(L_KEYS + ['DATA_CONFIG.DATA_PROCESSOR']), 'L2: x4 L = item 98 x4 C1 (38483) except %s' % ', '.join(k))
    rd, pd = dict(row.DATA_CONFIG), dict(parent.DATA_CONFIG)
    rd.pop('DATA_PROCESSOR'); pd.pop('DATA_PROCESSOR')
    c.check(rd == pd and no_budget(row.DATA_CONFIG) == no_budget(parent.DATA_CONFIG),
            'L2: training block = the data parent\'s (the census input) except the budget')
    c.check(list(row.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == X4_LIST and not c.diff_keys(row.MODEL, oracle.MODEL),
            'L2: MODEL = x4 Waymo oracle MODEL (differences: %s)' % ', '.join(c.diff_keys(row.MODEL, oracle.MODEL)))
    ref = c.plain(c.load(row.DATA_CONFIG.HIST_DIST_REFERENCE_CFG))
    px4 = c.plain(c.load(P_X4))
    c.check(not c.diff_keys(ref.DATA_CONFIG, px4.DATA_CONFIG), 'L3: reference training block = x4 P row (38482) data')
    c.check(list(ref.DATA_CONFIG.POINT_CLOUD_RANGE) == list(row.DATA_CONFIG.POINT_CLOUD_RANGE),
            'L3: POINT_CLOUD_RANGE %s on both' % list(row.DATA_CONFIG.POINT_CLOUD_RANGE))
    check_budget(cdir, 'Waymo L', L_ROW, L_PARENT, 'DATA_CONFIG', row.DATA_CONFIG, True)
    c.check(c.budget(row.DATA_CONFIG_TAR) == c.budget(c1pb.DATA_CONFIG_TAR) == {'train': 28672, 'test': 28672},
            'B: Waymo L eval block budget %s = C1\'s (nuScenes TRAIN census of 30415)' % c.budget(row.DATA_CONFIG_TAR))
    c.check(row.OPTIMIZATION == c1x4.OPTIMIZATION and row.OPTIMIZATION.NUM_EPOCHS == 7,
            'L2: OPTIMIZATION = x4 C1\'s (epochs %d)' % row.OPTIMIZATION.NUM_EPOCHS)


def check_oracle(cdir, oracle, key, row_file, tr_name, cp_train, cp_score, family, epochs):
    print('\n== %s oracle' % key, flush=True)
    row = c.plain(c.load(row_file))
    cpt = c.plain(c.load(cp_train))
    cps = c.plain(c.load(cp_score)) if cp_score else cpt
    fam = c.plain(c.load(family))
    rb, cb = blocks(row), blocks(cpt)
    c.check(sorted(rb) == sorted(cb) == sorted([tr_name]), 'O1: training block(s) %s = cell\'s %s' % (sorted(rb), sorted(cb)))
    pairs = [(tr_name, rb.get(tr_name), cb.get(tr_name), True), ('DATA_CONFIG_TAR', row.DATA_CONFIG_TAR, cps.DATA_CONFIG_TAR, False)]
    for name, mine, cell, training in pairs:
        if mine is None or cell is None:
            c.check(False, 'O1: %s %s missing' % (key, name))
            continue
        k = [x for x in c.diff_keys(mine, cell) if x != 'DATA_PROCESSOR']
        inert = (not mine.get('EVAL_FOV_FILTER', False) and not cell.get('EVAL_FOV_FILTER', False))
        k = [x for x in k if not (inert and x in ('EVAL_FOV_DEGREE', 'EVAL_FOV_HEADING'))]
        c.check(not k, 'O1: %s %s = cell\'s except DATA_PROCESSOR (other differences: %s)' % (key, name, ', '.join(k)))
        want = TRAIN_STEPS if training else EVAL_STEPS
        c.check(steps(mine) == want, 'O2: %s %s steps %s' % (key, name, steps(mine)))
        for s in ('mask_points_and_boxes_outside_range', 'shuffle_points'):
            c.check(step(mine, s) == step(cell, s), 'O2: %s %s %s as the cell\'s' % (key, name, s))
        if training:
            c.check(step(mine, 'drop_empty_gt_boxes') == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1},
                    'O2: %s recount MIN_POINTS 1 right after the budget' % key)
        census_cfg = row_file
        check_budget(cdir, key, row_file, census_cfg, name, mine, training)
    c.check(row.DATA_CONFIG_TAR.DATA_SPLIT['test'] == 'val', 'O1: %s eval block test split %s' % (
        key, row.DATA_CONFIG_TAR.DATA_SPLIT['test']))
    c.check(row.CLASS_NAMES == cpt.CLASS_NAMES and row.get('ONTOLOGY') == cpt.get('ONTOLOGY'),
            'O1: %s CLASS_NAMES %s, ONTOLOGY %s as the cell' % (key, row.CLASS_NAMES, row.get('ONTOLOGY')))
    k = c.diff_keys(row.MODEL, oracle.MODEL)
    c.check(k in ([], [MS]), 'O3: %s MODEL = x4 Waymo oracle MODEL except %s' % (key, ', '.join(k) or 'nothing'))
    ms = [list(map(float, r)) for r in row.MODEL.POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size]
    c.check(MEANS[key] is not None and ms == MEANS[key], 'O3: %s mean_size %s = training-block label means %s' % (
        key, ms, MEANS[key]))
    k = c.diff_keys(row.OPTIMIZATION, fam.OPTIMIZATION)
    c.check(k in ([], ['NUM_EPOCHS']), 'O4: %s OPTIMIZATION = IA-SSD family (%s) except %s' % (
        key, Path(family).name, ', '.join(k) or 'nothing'))
    c.check(row.OPTIMIZATION.NUM_EPOCHS == cpt.OPTIMIZATION.NUM_EPOCHS == epochs,
            'O4: %s epochs %d = cell\'s %d' % (key, row.OPTIMIZATION.NUM_EPOCHS, cpt.OPTIMIZATION.NUM_EPOCHS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--census_dir', default=CENSUS_DIR)
    a = ap.parse_args()
    os.chdir(TOOLS)
    oracle = c.plain(c.load(ORACLE))
    for f in [L_ROW, L_PARENT] + [o[1] for o in ORACLES]:
        text = Path(f).read_text()
        c.check('BUDGET PENDING' not in text and 'MEAN_SIZE PENDING' not in text, 'B: %s has no PENDING marker' % Path(f).name)
    check_l(a.census_dir, oracle)
    for o in ORACLES:
        check_oracle(a.census_dir, oracle, *o)
    print('\n%d check(s) failed' % len(c.FAILS) if c.FAILS else '\nall item-98 phase-2 config checks passed')
    return 1 if c.FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
