"""Item 115 (experiments_md 20261003_05 §5 item 115): the factor swaps of Table S1 that were never re-scored under AdaBN,
re-scored with full AdaBN on their target's validation set (the paper session relaying its user's 「採点しましょう」, 2026-12-08,
referees E and F; this session's user decides the launch). Saved checkpoints only; nothing is trained. ANALYSIS: target
labels score only, the AdaBN statistics read no label, nothing selects a method.

One row table for the launcher (scripts/_item115_evals_20261208.sh), its CPU successor (rule A and the reader,
scripts/_item115_rulea_20261208.sh), the reader (analysis/item115_read.py) and the tests (tests/test_item115.py). Host
python, standard library only.

Rows, per target, at the two seeds of Table S1 (666 / 667), each the checkpoint of the final epoch:
  O     the target oracle                         R5   pitch by the source's ground slope
  R6    box scale to nuScenes' median car size     R7   car labels ignored per range bin
  R7r   random label drop, same share kept         R9   background points halved
  RS    side LiDARs removed (Waymo)                R11  weak returns removed;  R11r  its random cut, same number of points
Each row's training config is the target oracle's config plus one DATA_CONFIG key (TRAIN_FACTOR_SWAP, or LIDAR_INDICES for
RS), so the oracle's config scores every row of its target (the same model; DATA_CONFIG_TAR is the oracle's).

AdaBN = `analysis/adabn_eval.sh <cfg> <ckpt> target 1.0`: every BatchNorm re-estimated on 1,000 strided frames of the eval
config's DATA_CONFIG_TAR TRAIN split (the target's unperturbed training clouds), eval-mode view, no labels, no BEV mask, no
point crop (items 42a / 100 / 113). PandarGT's clouds are its own (already inside its cone), as in item 100.
The first row of each target is the procedure check: O seed 666 scored as saved (`none`) through the same path.

    python3 analysis/item115_rows.py --rows             # "tag target row seed job epoch eval_cfg stats", in launch order
    python3 analysis/item115_rows.py --rule_a_json      # [tag, result.pkl, device, cone] of the PandaSet rows
"""
import argparse
import json
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
A = 'cfgs/da-ieee-access/centerpoint-'
AA = 'cfgs/da-ieee-access-analysis/'
S2 = AA + 'factorswap-s2/centerpoint-factorswap-s2-'
NW = AA + 'factorswap-n2w/centerpoint-factorswap-n2w-'
FP = AA + 'factorswap-pandaset/centerpoint-factorswap-pandaset-'
L64 = AA + 'factorswap-lyft64/centerpoint-factorswap-lyft64-'
L40 = AA + 'factorswap-lyft40/centerpoint-factorswap-lyft40-'
I73 = AA + 'item73/centerpoint-item73-'

TARGETS = ['kitti', 'l64', 'l40', 'pgt', 'p64', 'waymo']
NAME = {'kitti': 'KITTI (moderate, camera FOV)', 'waymo': 'Waymo (every 5th frame)', 'p64': 'PandaSet-64 (rule A, 360 deg)',
        'l64': 'Lyft-64 (all objects)', 'l40': 'Lyft-40 (all objects)', 'pgt': 'PandaSet-GT (rule A in its cone)'}
EVAL = {'kitti': A + 'sourceonly-kitti2kitti-noros-zshift.yaml', 'waymo': A + 'sourceonly-waymo2waymo.yaml',
        'p64': A + 'pandaset-spin2spin.yaml', 'l64': L64 + 'oracle.yaml', 'l40': L40 + 'oracle.yaml',
        'pgt': A + 'pandaset-flash2flash.yaml'}
EPOCH = {'kitti': 152, 'waymo': 7, 'p64': 115, 'l64': 30, 'l40': 30, 'pgt': 115}
# PandaSet rows: (device, cone) for analysis/pandaset_eval_protocols.py (0 = Pandar64 spin, 1 = PandarGT flash).
RULE_A = {'p64': (0, False), 'pgt': (1, True)}

# (target, row): (training config, {seed: training job}). Jobs from each job's log (cfg_file); tests/test_item115.py
# checks every pair against the log when the log is on disk.
JOBS = {
    ('kitti', 'O'): (EVAL['kitti'], {666: 26843, 667: 31817}),
    ('kitti', 'R5'): (S2 + 'r5-pitch.yaml', {666: 31415, 667: 32297}),
    ('kitti', 'R6'): (S2 + 'r6-labelsize.yaml', {666: 31416, 667: 31950}),
    ('kitti', 'R7'): (S2 + 'r7-labelrange.yaml', {666: 31417, 667: 32130}),
    ('kitti', 'R11'): (S2 + 'r11-reflection.yaml', {666: 32141, 667: 32356}),
    ('kitti', 'R11r'): (S2 + 'r11r-reflection-random.yaml', {666: 32143, 667: 32362}),
    ('l64', 'O'): (EVAL['l64'], {666: 31976, 667: 32126}),
    ('l64', 'R5'): (L64 + 'r5-pitch.yaml', {666: 32292, 667: 32364}),
    ('l64', 'R6'): (L64 + 'r6-labelsize.yaml', {666: 32075, 667: 32353}),
    ('l64', 'R7'): (L64 + 'r7-labelrange.yaml', {666: 32083, 667: 32127}),
    ('l64', 'R7r'): (L64 + 'r7r-labelrandom.yaml', {666: 32440, 667: 32441}),
    ('l40', 'O'): (EVAL['l40'], {666: 31978, 667: 32128}),
    ('l40', 'R5'): (L40 + 'r5-pitch.yaml', {666: 32293, 667: 32370}),
    ('l40', 'R6'): (L40 + 'r6-labelsize.yaml', {666: 32010, 667: 32354}),
    ('l40', 'R7'): (L40 + 'r7-labelrange.yaml', {666: 32033, 667: 32129}),
    ('pgt', 'O'): ('cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', {666: 29328, 667: 29603}),
    ('pgt', 'R5'): (I73 + 'r5-pitch.yaml', {666: 37755, 667: 37863}),
    ('pgt', 'R6'): (I73 + 'r6-labelsize.yaml', {666: 37826, 667: 38109}),
    ('pgt', 'R7'): (I73 + 'r7-labelrange.yaml', {666: 37831, 667: 37865}),
    ('pgt', 'R7r'): (I73 + 'r7r-labelrandom.yaml', {666: 38105, 667: 38107}),
    ('pgt', 'R9'): (I73 + 'r9-bg050.yaml', {666: 37837, 667: 37866}),
    ('p64', 'O'): (A + 'pandaset-spin2flash.yaml', {666: 26389, 667: 32124}),   # 32124: spin2spin (same model; test)
    ('p64', 'R5'): (FP + 'r5-pitch.yaml', {666: 31979, 667: 32303}),
    ('p64', 'R6'): (FP + 'r6-labelsize.yaml', {666: 31980, 667: 32335}),
    ('p64', 'R7'): (FP + 'r7-labelrange.yaml', {666: 31981, 667: 32125}),
    ('p64', 'R7r'): (FP + 'r7r-labelrandom.yaml', {666: 32444, 667: 32458}),
    ('p64', 'R9'): (FP + 'r9-bg050.yaml', {666: 32084, 667: 32337}),
    ('p64', 'R11'): (FP + 'r11-reflection.yaml', {666: 32171, 667: 32348}),
    ('p64', 'R11r'): (FP + 'r11r-reflection-random.yaml', {666: 32176, 667: 32437}),
    ('waymo', 'O'): (EVAL['waymo'], {666: 31624, 667: 31811}),
    ('waymo', 'R5'): (NW + 'r5-pitch.yaml', {666: 31619, 667: 32299}),
    ('waymo', 'R6'): (NW + 'r6-labelsize.yaml', {666: 31620, 667: 32300}),
    ('waymo', 'R7'): (NW + 'r7-labelrange.yaml', {666: 31621, 667: 31812}),
    ('waymo', 'R7r'): (NW + 'r7r-labelrandom.yaml', {666: 32442, 667: 32457}),
    ('waymo', 'R9'): (NW + 'r9-bg050.yaml', {666: 31622, 667: 31813}),
    ('waymo', 'RS'): (NW + 'rs-toponly.yaml', {666: 31618, 667: 31951}),
    ('waymo', 'R11'): (NW + 'r11-reflection.yaml', {666: 32142, 667: 32301}),
    ('waymo', 'R11r'): (NW + 'r11r-reflection-random.yaml', {666: 32144, 667: 32302}),
}
TRAIN_OVERRIDE = {('p64', 'O', 667): A + 'pandaset-spin2spin.yaml'}

# Launch order: the procedure checks, then per target the oracle and the rows the paper session asked for (cheapest targets
# first, Waymo last), then the weak-return rows it asked for "only if cheap" (Waymo's last of all).
ASKED = {'kitti': ['O', 'R6', 'R5', 'R7'], 'l64': ['O', 'R5', 'R7', 'R7r', 'R6'], 'l40': ['O', 'R5', 'R7', 'R6'],
         'pgt': ['O', 'R7', 'R7r', 'R5', 'R9', 'R6'], 'p64': ['O', 'R7', 'R7r', 'R5', 'R9', 'R6'],
         'waymo': ['O', 'R9', 'R7', 'R7r', 'R5', 'R6', 'RS']}
WEAK = [('kitti', 'R11'), ('kitti', 'R11r'), ('p64', 'R11'), ('p64', 'R11r'), ('waymo', 'R11'), ('waymo', 'R11r')]
SEEDS = (666, 667)

# Procedure check: O seed 666 scored as saved through the same path reproduces Table S1's oracle cell (Car BEV AP_R40 at
# IoU 0.7; item 113's ORACLE / item 89's gap row) within TOL. 'log' = the evaluation's KITTI-metric block, 'ruleA' = rule A.
RECORDED_O666 = {'kitti': (80.3301, 'log'), 'waymo': (65.6287, 'log'), 'p64': (81.6711, 'ruleA'),
                 'l64': (62.3439, 'log'), 'l40': (76.6002, 'log'), 'pgt': (81.7482, 'ruleA')}
TOL = 0.05


def train_cfg(target, row, seed):
    return TRAIN_OVERRIDE.get((target, row, seed), JOBS[(target, row)][0])


def tag(target, row, seed, job, stats):
    return 'i115_%s_%s_s%d_%d_%s' % (target, row, seed, job, 'none' if stats == 'none' else 'ada')


def _rows():
    rows = []  # target, row, seed, job, epoch, eval cfg, training cfg, stats
    for t in TARGETS:
        rows.append((t, 'O', 666, JOBS[(t, 'O')][1][666], EPOCH[t], EVAL[t], train_cfg(t, 'O', 666), 'none'))
    for t in TARGETS:
        for r in ASKED[t]:
            for s in SEEDS:
                rows.append((t, r, s, JOBS[(t, r)][1][s], EPOCH[t], EVAL[t], train_cfg(t, r, s), 'target'))
    for t, r in WEAK:
        for s in SEEDS:
            rows.append((t, r, s, JOBS[(t, r)][1][s], EPOCH[t], EVAL[t], train_cfg(t, r, s), 'target'))
    return rows


ROWS = _rows()


def result_pkl(target, row, seed, job, epoch, cfg, stats):
    """Where adabn_eval.py writes result.pkl (--extra_tag = --eval_tag = tag; output keyed by the EVAL config)."""
    t = tag(target, row, seed, job, stats)
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return REPO / 'output' / group / stem / t / 'eval' / ('epoch_%d' % epoch) / t / 'result.pkl'


def rule_a_rows():
    return [[tag(t, r, s, j, st), str(result_pkl(t, r, s, j, ep, cfg, st)), RULE_A[t][0], RULE_A[t][1]]
            for t, r, s, j, ep, cfg, _, st in ROWS if t in RULE_A]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', action='store_true')
    p.add_argument('--rule_a_json', action='store_true')
    args = p.parse_args()
    if args.rows:
        for t, r, s, j, ep, cfg, _, st in ROWS:
            print(tag(t, r, s, j, st), t, r, s, j, ep, cfg, st)
    elif args.rule_a_json:
        print(json.dumps(rule_a_rows(), indent=1))
    else:
        p.print_help()


if __name__ == '__main__':
    main()
