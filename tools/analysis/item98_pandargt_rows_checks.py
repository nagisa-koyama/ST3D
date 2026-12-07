"""Item 98's x4 PandarGT rows (phase 3): config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU, seconds; from
ST3D/tools inside the container:  python analysis/item98_pandargt_rows_checks.py [--census_dir DIR] [--override ROW=PATH ...]

Rows (this session's user, 2026-12-06 ~11:50 JST: a target's P / L / C1 go in once its oracle passes its gate, seed 666,
1 GPU x 6; PandarGT's oracle 38488 passed 2026-12-07 15:35 JST):
  P   item98/iassd-x4-lattice-pb-pandargt.yaml    CenterPoint P 37743 (item 73 row 2, item73/centerpoint-item73-p-lattice)
  L   item98/iassd-x4-latcount-pb-pandargt.yaml   CenterPoint L 37748 (item 73 row 3, item73/centerpoint-item73-l-latcount)
  C1  item98/iassd-x4-density-pb-pandargt.yaml    CenterPoint C1 37723 (item 73 row 1, item73/centerpoint-item73-c1-density)
  O   item98/iassd-x4-oracle-pb-pandargt.yaml (38488); CenterPoint O = item 73's oracle config centerpoint-pandaset-flash2flash
      (R1 29328's training block, 29329's eval block)

G1. Row = the x4 PandarGT oracle O except DATA_CONFIG.TRAIN_FACTOR_SWAP and (the budget) DATA_CONFIG.DATA_PROCESSOR, whose
    steps equal O's but for sample_points' NUM_POINTS.
G2. The CenterPoint cell = CenterPoint O except exactly DATA_CONFIG.TRAIN_FACTOR_SWAP; the row's TRAIN_FACTOR_SWAP equals the
    cell's, and equals the values the cell's training log printed (error_<job>_*.txt: train.py on the cell's config, seed
    666, every cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP line).
G3. Training block = the cell's except exactly the keys by which O's training block differs from CenterPoint O's (the
    processor only).
G4. Processor mask -> sample_points -> drop_empty_gt_boxes (MIN_POINTS 1) -> shuffle_points; mask and shuffle as O's and the
    cell's; no sample_points_by_voxels step.
G5. DATA_CONFIG_TAR, MODEL, OPTIMIZATION, CLASS_NAMES and ONTOLOGY are O's: PandarGT val (LIDAR_DEVICE 1) in the 60-deg cone
    (EVAL_FOV_FILTER), at O's eval budget 73,728 (rule PB's census of that block on PandarGT TRAIN, 38485); the eval block
    equals the cell's but the processor; the x4 NPOINT_LIST; PandarGT TRAIN label means as mean_size; epochs 115 = the
    cell's.
G6. The swap values against their derivation file /home/koyama/data/item73/stats.json (CPU job 37529): C1's RANGE_KEEP =
    edges / density.rate (4 decimals); P's LATTICE_THIN = the fitted origin in the loader frame (4 decimals) and the lattice
    parameters; L's LATTICE_COUNT = P's LATTICE_THIN keys plus EDGES = stats.json's edges.
B.  The training budget is rule PB's value from the census JSON of THAT file (DATA_CONFIG, TRAIN split, training mode); the
    file holds no BUDGET PENDING marker.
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
from item98_kitti_rows_checks import Checks, flat, same_values, logged_swap, log_lines, census_value  # noqa: E402

D = 'cfgs/da-ieee-access/'
T = 'cfgs/da-ieee-access-analysis/item73/'
I98 = 'cfgs/da-ieee-access-analysis/item98/'
O = I98 + 'iassd-x4-oracle-pb-pandargt.yaml'
CP_O = D + 'centerpoint-pandaset-flash2flash.yaml'
ROWS = {  # row: (config, CenterPoint cell config, CenterPoint cell job)
    'P': (I98 + 'iassd-x4-lattice-pb-pandargt.yaml', T + 'centerpoint-item73-p-lattice.yaml', 37743),
    'L': (I98 + 'iassd-x4-latcount-pb-pandargt.yaml', T + 'centerpoint-item73-l-latcount.yaml', 37748),
    'C1': (I98 + 'iassd-x4-density-pb-pandargt.yaml', T + 'centerpoint-item73-c1-density.yaml', 37723),
}
SWAP_KEY = {'P': 'LATTICE_THIN', 'L': 'LATTICE_COUNT', 'C1': 'RANGE_KEEP'}
SWAP = 'DATA_CONFIG.TRAIN_FACTOR_SWAP'
NP = [[16384], [4096], [2048], [1024], [-1], [1024]]
PGT_MEANS = [[4.51, 1.92, 1.69], [0.85, 0.82, 1.81], [2.14, 0.70, 1.40]]
TRAIN_STEPS = ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']
EPOCHS = 115
EVAL_BUDGET = 73728
CENSUS_DIR = '/home/koyama/data/item98/phase4_pandaset_cpu/census'
O_EVAL_CENSUS = '/home/koyama/data/item98/phase2_cpu/census/iassd-x4-oracle-pb-pandargt__DATA_CONFIG_TAR__train.json'
STATS_JSON = '/home/koyama/data/item73/stats.json'


def expected_swaps(stats):
    """{row: TRAIN_FACTOR_SWAP} derived from item 73's stats.json, as item73_flash_stats.py configs wrote them."""
    lat = dict(ORIGIN=[round(v, 4) for v in stats['pandargt']['origin_loader_frame']], **stats['pandargt']['lattice']['params'])
    return {'P': {'LATTICE_THIN': lat},
            'L': {'LATTICE_COUNT': dict(lat, EDGES=list(stats['edges']))},
            'C1': {'RANGE_KEEP': {'EDGES': list(stats['edges']), 'RATE': [round(v, 4) for v in stats['density']['rate']]}}}


def check_row(name, row_file, cdir=CENSUS_DIR, census_cfg=None, chk=None, logs=True):
    """Every check of one row; returns the failures. `census_cfg` names the file whose census sets the budget (default the
    row file itself); `logs` False skips the CenterPoint log lookup (tests on synthetic configs)."""
    chk = chk or Checks()
    cfg_file, cp_file, job = ROWS[name]
    census_cfg = census_cfg or cfg_file
    print('\n== PandarGT %s (%s; CenterPoint cell %d)' % (name, row_file, job), flush=True)
    row, o, cp, cpo = (c.plain(c.load(f)) for f in (row_file, O, cp_file, CP_O))
    tb = row.DATA_CONFIG
    # G1
    k = c.diff_keys(row, o)
    chk(SWAP in k and set(k) <= {SWAP, 'DATA_CONFIG.DATA_PROCESSOR'} and no_budget(tb) == no_budget(o.DATA_CONFIG),
        'G1: row = x4 PandarGT O (38488) except %s, processor equal but for the budget (%s -> %s)' % (
            ', '.join(k), c.budget(o.DATA_CONFIG), c.budget(tb)))
    # G2
    k = c.diff_keys(cp, cpo)
    chk(k == [SWAP], 'G2: CenterPoint %s %d = CenterPoint O (flash2flash) + %s' % (name, job, ', '.join(k)))
    sw = tb.get('TRAIN_FACTOR_SWAP', {})
    chk(list(sw) == [SWAP_KEY[name]] and same_values(sw, cp.DATA_CONFIG.get('TRAIN_FACTOR_SWAP', {})),
        'G2: TRAIN_FACTOR_SWAP = CenterPoint %s\'s (%s)' % (name, list(flat(sw))))
    if logs:
        lines = log_lines(job)
        if lines is None:
            chk(False, 'G2: the log of %d is not in tools/logs' % job)
        else:
            lc, seed, lsw = logged_swap(lines)
            chk(lc == cp_file and seed == '666' and same_values(sw, lsw),
                'G2: %d\'s log: train.py on %s, seed %s, TRAIN_FACTOR_SWAP %s as the row\'s' % (
                    job, lc, seed, 'equal' if same_values(sw, lsw) else 'DIFFERENT (%s)' % lsw))
    # G3
    want = c.diff_keys(o.DATA_CONFIG, cpo.DATA_CONFIG)
    k = c.diff_keys(tb, cp.DATA_CONFIG)
    chk(want == ['DATA_PROCESSOR'] and k == want, 'G3: training block = CenterPoint %s\'s except %s (O vs CenterPoint O: %s)'
        % (name, ', '.join(k), ', '.join(want)))
    # G4
    chk(steps(tb) == TRAIN_STEPS, 'G4: steps %s' % steps(tb))
    for s in ('mask_points_and_boxes_outside_range', 'shuffle_points'):
        chk(step(tb, s) == step(o.DATA_CONFIG, s) == step(cp.DATA_CONFIG, s), 'G4: %s as O\'s and CenterPoint\'s' % s)
    chk(step(tb, 'drop_empty_gt_boxes') == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}, 'G4: recount MIN_POINTS 1')
    # G5
    for key in ('DATA_CONFIG_TAR', 'MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY'):
        chk(row.get(key) == o.get(key), 'G5: %s = the x4 PandarGT oracle\'s' % key)
    t = row.DATA_CONFIG_TAR
    ocen = json.load(open(O_EVAL_CENSUS))
    k = c.diff_keys(t, cp.DATA_CONFIG_TAR)
    chk((t.DATASET, t.LIDAR_DEVICE, t.DATA_SPLIT['test'], t.EVAL_FOV_FILTER, float(t.EVAL_FOV_DEGREE), float(t.EVAL_FOV_HEADING))
        == ('PandasetDataset', 1, 'val', True, 60.0, 0.0) and tb.LIDAR_DEVICE == 1
        and c.budget(t) == {'train': EVAL_BUDGET, 'test': EVAL_BUDGET} and ocen['summary']['pb_budget'] == EVAL_BUDGET
        and ocen['split'] == 'train' and ocen['cfg_file'] == O and k == ['DATA_PROCESSOR'],
        'G5: eval block %s device %s %s, cone filter %s %s deg, budget %s (census of O\'s eval block: %s); differs from '
        'CenterPoint %s\'s eval block in %s' % (t.DATASET, t.LIDAR_DEVICE, t.DATA_SPLIT['test'], t.EVAL_FOV_FILTER,
                                                t.EVAL_FOV_DEGREE, c.budget(t), ocen['summary']['pb_budget'], name,
                                                ', '.join(k)))
    chk(list(row.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == NP and
        [list(map(float, r)) for r in row.MODEL.POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size] == PGT_MEANS,
        'G5: NPOINT_LIST x4, mean_size PandarGT TRAIN\'s')
    chk(row.OPTIMIZATION.NUM_EPOCHS == cp.OPTIMIZATION.NUM_EPOCHS == EPOCHS and row.OPTIMIZATION.BATCH_SIZE_PER_GPU ==
        o.OPTIMIZATION.BATCH_SIZE_PER_GPU, 'G5: epochs %d (CenterPoint %d)' % (row.OPTIMIZATION.NUM_EPOCHS,
                                                                            cp.OPTIMIZATION.NUM_EPOCHS))
    # G6
    exp = expected_swaps(json.load(open(STATS_JSON)))[name]
    chk(same_values(sw, exp), 'G6: %s = stats.json\'s (37529) %s' % (SWAP_KEY[name], list(flat(exp))))
    if name == 'L':
        p_sw = c.plain(c.load(ROWS['P'][0])).DATA_CONFIG.TRAIN_FACTOR_SWAP.LATTICE_THIN
        lc_keys = {kk: v for kk, v in sw.get('LATTICE_COUNT', {}).items() if kk != 'EDGES'}
        chk(same_values(lc_keys, p_sw), 'G6: L\'s lattice keys = the P row\'s LATTICE_THIN')
    # B
    js, path = census_value(cdir, census_cfg)
    if js is None:
        chk(False, 'B: census %s missing' % path)
    else:
        pb = js['summary']['pb_budget']
        chk(js['cfg_file'] == census_cfg and js['block'] == 'DATA_CONFIG' and js['split'] == 'train' and js['pb_value']
            and js['built'].startswith('training mode') and c.budget(tb) == {'train': pb, 'test': pb}
            and 'sample_points_by_voxels' not in steps(tb),
            'B: budget %s = rule PB %d (P99 %.0f, median %.0f of %d frames, %s)' % (
                c.budget(tb), pb, js['summary']['n_in']['p99'], js['summary']['n_in']['median'], js['summary']['frames'],
                Path(path).name))
    chk('BUDGET PENDING' not in Path(TOOLS / row_file if not os.path.isabs(row_file) else row_file).read_text(),
        'B: %s has no BUDGET PENDING marker' % Path(row_file).name)
    return chk.fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--census_dir', default=CENSUS_DIR)
    ap.add_argument('--override', nargs='*', default=[], help='ROW=PATH: check that file as the row, its budget against the '
                    'real row\'s census (wrong-input runs only: the run must then fail)')
    a = ap.parse_args(argv)
    over = dict(o.split('=', 1) for o in a.override)
    assert set(over) <= set(ROWS), over
    os.chdir(TOOLS)
    chk = Checks()
    for name, (f, _, _) in ROWS.items():
        check_row(name, over.get(name, f), a.census_dir, census_cfg=f, chk=chk)
    print('\n%d check(s) failed' % len(chk.fails) if chk.fails else '\nall item-98 PandarGT row config checks passed')
    return 1 if chk.fails else 0


if __name__ == '__main__':
    sys.exit(main())
