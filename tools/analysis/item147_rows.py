"""experiments_md 20261003_05 §5 item 147: same-target pairs of opposite direction, as trained and under full AdaBN, so that
AdaBN's gain can be set against the pair's direction (R1) and against the as-trained loss (referee J; the paper session's
requests of 2026-12-22 ~22:00 and ~22:20 JST, its user's 「価値がありそうならお願いします」 and 「1, 2」). ANALYSIS: saved checkpoints
rescored, nothing trained here; target labels only score; AdaBN statistics and directions read unlabelled TRAIN clouds.

Standard library only (the runner calls it on the host). The twins themselves are written by make_item147_configs.py.

Source detectors (main = the one-GPU detector of each source where it exists, the paper session's ~22:20 request):
  W1   Waymo source-only, 1 GPU x 6 (the W->N pair of Appendix B; 26398 / 38714, centerpoint-sourceonly-waymo.yaml, epoch 7)
  L40  O_L40, 1 GPU x 6 (31978 / 32128, epoch 30)
  L64  O_L64, 1 GPU x 6 (31976 / 32126, epoch 30)
  P1   the PandaSet-64 oracle at 1 GPU x 6 (option 2, not trained yet: jobs None until this session's user approves it)
  W2   O2, 2 GPUs x 3, per-GPU BN (31624 / 31811, epoch 7): beside, the layout comparison of the Waymo source
  P2   O_P, 2 GPUs x 3, per-GPU BN (26389 / 32124, epoch 115): the PandaSet-64 source until P1 exists, then beside
Targets and their usual protocol: KITTI (moderate, camera-FOV box filter), Waymo (val every 5th frame), PandaSet-64 (rule A,
360 deg, scored on CPU), Lyft-64 and Lyft-40 (val), Car BEV AP_R40 at IoU 0.7.

    python3 analysis/item147_rows.py --rows <target> [...] --kept <kept targets>   # tag cfg job epoch stats under plan(kept)
    python3 analysis/item147_rows.py --checks <scored targets>                     # the procedure checks the run needs
    python3 analysis/item147_rows.py --rule_a_json <target> [...] --kept <kept>    # [tag, result.pkl, 0, false], PandaSet-64
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path('/home/koyama/code/ST3D')
OUT = Path('/home/koyama/data/item147')
CFG_DIR = 'cfgs/da-ieee-access-analysis/item147'
SEEDS = (666, 667)
STATS = ('none', 'target')

W2N = 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo.yaml'
W_ORACLE = 'cfgs/da-ieee-access/centerpoint-sourceonly-waymo2waymo.yaml'
N2K = 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2kitti.yaml'
P_ORACLE = 'cfgs/da-ieee-access/centerpoint-pandaset-spin2spin.yaml'
L64_ORACLE = 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml'
L40_ORACLE = 'cfgs/da-ieee-access-analysis/factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml'
I135_L40_L64 = 'cfgs/da-ieee-access-analysis/item135/centerpoint-item135-ol40-on-lyft64-ruleg.yaml'

SRC = {
    'W1': dict(cfg=W2N, block=('DATA_CONFIG',), jobs=(26398, 38714), epoch=7, layout='1 GPU x 6', short='w1',
               dataset='waymo', name='Waymo source-only, 1 GPU (26398 / 38714)'),
    'L40': dict(cfg=L40_ORACLE, block=('DATA_CONFIGS', 'LYFT_40BEAM'), jobs=(31978, 32128), epoch=30, layout='1 GPU x 6',
                short='ol40', dataset='lyft40', name='O_L40 (31978 / 32128)'),
    'L64': dict(cfg=L64_ORACLE, block=('DATA_CONFIG',), jobs=(31976, 32126), epoch=30, layout='1 GPU x 6', short='ol64',
                dataset='lyft64', name='O_L64 (31976 / 32126)'),
    'P1': dict(cfg=P_ORACLE, block=('DATA_CONFIG',), jobs=None, epoch=115, layout='1 GPU x 6', short='op1',
               dataset='pandaset64', name='PandaSet-64 oracle, 1 GPU (option 2; not trained)'),
    'W2': dict(cfg=W_ORACLE, block=('DATA_CONFIG',), jobs=(31624, 31811), epoch=7, layout='2 GPUs x 3, per-GPU BN',
               short='w2', dataset='waymo', name='O2 (31624 / 31811)'),
    'P2': dict(cfg=P_ORACLE, block=('DATA_CONFIG',), jobs=(26389, 32124), epoch=115, layout='2 GPUs x 3, per-GPU BN',
               short='op2', dataset='pandaset64', name='O_P (26389 / 32124)'),
}
# twin per (source detector family, target): P1 and P2 share the spin2spin recipe and so one twin ('op')
TGT = {
    'K': dict(dataset='kitti', cfg=N2K, short='kitti', oracle=(79.93, 79.93), rule_a=False,
              name='KITTI (moderate, camera-FOV box filter)', oracle_src='Table 8, three-seed mean (item 136)'),
    'W': dict(dataset='waymo', cfg=W_ORACLE, short='waymo', oracle=(65.63, 65.62), rule_a=False,
              name='Waymo (val, every 5th frame)', oracle_src='O2 31624 / 31811 in-run'),
    'P64': dict(dataset='pandaset64', cfg=P_ORACLE, short='pandaset64', oracle=(81.67, 81.85), rule_a=True,
                name='PandaSet-64 (rule A, 360 deg)', oracle_src='O_P 26389 / 32124, rule A'),
    'L64': dict(dataset='lyft64', cfg=L64_ORACLE, short='lyft64', oracle=(62.34, 62.54), rule_a=False,
                name='Lyft-64 (val)', oracle_src='O_L64 31976 / 32126 in-run'),
    'L40': dict(dataset='lyft40', cfg=L40_ORACLE, short='lyft40', oracle=(76.60, 76.66), rule_a=False,
                name='Lyft-40 (val)', oracle_src='O_L40 31978 / 32128 in-run'),
}
DATASETS = ('waymo', 'lyft40', 'lyft64', 'pandaset64')       # the four source datasets of R1
# pairs already scored by the same procedure (adabn_eval.sh, 1,000 TRAIN frames, a6000 / a6000_ada), reused: the item's twin
# equals item 147's twin (tests/test_item147.py), and the reader takes the values from that item's reader JSON
REUSED = {('W2', 'K'): ('/home/koyama/data/item136/read_item136.json', 'i136_w-on-kitti-ruleg_%s_s%d_%d',
                        'cfgs/da-ieee-access-analysis/item136/centerpoint-item136-w-on-kitti-ruleg.yaml'),
          ('W2', 'L64'): ('/home/koyama/data/item136/read_item136.json', 'i136_w-on-lyft64-ruleg_%s_s%d_%d',
                          'cfgs/da-ieee-access-analysis/item136/centerpoint-item136-w-on-lyft64-ruleg.yaml'),
          ('W2', 'L40'): ('/home/koyama/data/item146/read_item146.json', 'i146_w-on-lyft40-ruleg_%s_s%d_%d',
                          'cfgs/da-ieee-access-analysis/item146/centerpoint-item146-w-on-lyft40-ruleg.yaml'),
          ('L40', 'L64'): ('/home/koyama/data/item135/read_item135.json', 'i135_ol40-on-lyft64-ruleg_%s_s%d_%d',
                           I135_L40_L64)}
# procedure checks: tag -> (cfg, job, epoch, stats, logged Car BEV R40 IoU 0.7, rule A?, what it checks, when needed).
# Each reference was scored on an a6000 / a6000_ada node, as these jobs run.
CHECKS = {
    'i147chk_W2onN_none_s666_31624': (W2N, 31624, 7, 'none', 26.5782, False, 'O2 on nuScenes (item 84; items 136 / 146)', 'always'),
    'i147chk_W1onN_none_s666_26398': (W2N, 26398, 7, 'none', 27.6692, False, 'W1 on nuScenes (item 114, 38716)', 'always'),
    'i147chk_OL40own_none_s667_32128': (L40_ORACLE, 32128, 30, 'none', 76.6579, False, 'O_L40 on its own val; the Lyft-40 block', 'always'),
    'i147chk_OL64own_none_s666_31976': (L64_ORACLE, 31976, 30, 'none', 62.3439, False, 'O_L64 on its own val; the Lyft-64 block', 'always'),
    'i147chk_OL40onL64_target_s666_31978': (I135_L40_L64, 31978, 30, 'target', 66.6991, False,
                                            'AdaBN on a Lyft TRAIN split (item 135)', 'always'),
    'i147chk_N2K_target_s666_25743': (N2K, 25743, 20, 'target', 65.2630, False,
                                      'the KITTI block and AdaBN on KITTI TRAIN (item 39 B1; item 136)', 'K'),
    'i147chk_OPown_none_s666_26389': (P_ORACLE, 26389, 115, 'none', 81.6711, True,
                                      'O_P on its own val, rule A 360 deg; the PandaSet-64 block (item 115)', 'always'),
    'i147chk_W2own_none_s666_31624': (W_ORACLE, 31624, 7, 'none', 65.6287, False, 'O2 on its own val; the Waymo block (item 115)', 'W'),
}
TOL = 0.05
# R1 pairs already read (items 137 / 146): item 147's run must reproduce each class and its N = 1 ratios within 0.001
RECORDED_R1 = {'W->K': ('/home/koyama/data/item137/direction/item137_direction.json', 'W->K'),
               'W->L_64': ('/home/koyama/data/item137/direction/item137_direction.json', 'W->L_64'),
               'L_40->L_64': ('/home/koyama/data/item137/direction/item137_direction.json', 'L_40->L_64'),
               'W->L_40': ('/home/koyama/data/item146/direction/item137_direction.json', 'W->L_40 at 1.68')}


def main_source(dataset):
    """The main detector of a source dataset: its one-GPU detector where it exists."""
    if dataset == 'pandaset64':
        return 'P1' if SRC['P1']['jobs'] else 'P2'
    return {'waymo': 'W1', 'lyft40': 'L40', 'lyft64': 'L64'}[dataset]


def twin_key(src):
    return 'op' if src in ('P1', 'P2') else SRC[src]['short']


def twin_path(src, tgt):
    return '%s/centerpoint-item147-%s-on-%s.yaml' % (CFG_DIR, twin_key(src), TGT[tgt]['short'])


def twins():
    """(source detector, target) of every twin make_item147_configs.py writes (one per recipe: P2 stands for P1)."""
    return [(s, t) for s in ('W1', 'W2', 'L40', 'L64', 'P2') for t in TGT if SRC[s]['dataset'] != TGT[t]['dataset']]


def direction_pairs():
    """(source dataset, target) of R1: four source datasets x five targets, the dataset itself excluded (16 pairs)."""
    return [(d, t) for d in DATASETS for t in TGT if d != TGT[t]['dataset']]


NAME_D = {'waymo': 'W', 'lyft40': 'L_40', 'lyft64': 'L_64', 'pandaset64': 'P_s'}
NAME_T = {'K': 'K', 'W': 'W', 'P64': 'P_s', 'L64': 'L_64', 'L40': 'L_40'}


def direction_name(dataset, tgt):
    return '%s->%s' % (NAME_D[dataset], NAME_T[tgt])


def kept_targets(classes):
    """Targets with at least one sparser and one denser source by R1. classes: {(dataset, target): 'denser' | 'sparser'}."""
    out = []
    for t in TGT:
        c = [v for (d, tt), v in classes.items() if tt == t]
        if 'denser' in c and 'sparser' in c:
            out.append(t)
    return out


def tag(src, tgt, stats, seed, job):
    return 'i147_%s-on-%s_%s_s%d_%d' % (SRC[src]['short'], TGT[tgt]['short'], stats, seed, job)


def sources_for(tgt):
    """Detectors scored on a target: the main detector of each other source dataset, plus W2 (and P2 once P1 exists)
    beside; W1 always (option 1)."""
    out = []
    for d in DATASETS:
        if d == TGT[tgt]['dataset']:
            continue
        out.append(main_source(d))
    if TGT[tgt]['dataset'] != 'waymo':
        out.append('W2')
    if SRC['P1']['jobs'] and TGT[tgt]['dataset'] != 'pandaset64':
        out.append('P2')
    return out


OPTION1 = ('K', 'L64')      # the one-GPU Waymo detector on KITTI and Lyft-64 whatever R1 returns (option 1)


def plan(kept):
    """{target: detectors read on it}: every candidate source of a kept target; on KITTI and Lyft-64 otherwise W1 (option 1)
    beside W2's record."""
    out = {}
    for t in TGT:
        if t in kept:
            out[t] = sources_for(t)
        elif t in OPTION1:
            out[t] = ['W1', 'W2']
    return out


def rows(targets, kept=None):
    """Scoring rows of these targets under plan(kept) (kept None: every candidate source of each target)."""
    p = plan(kept) if kept is not None else {t: sources_for(t) for t in TGT}
    out = []
    for t in targets:
        for s in p.get(t, []):
            if (s, t) in REUSED or not SRC[s]['jobs']:
                continue
            for i, seed in enumerate(SEEDS):
                job = SRC[s]['jobs'][i]
                for st in STATS:
                    out.append((tag(s, t, st, seed, job), twin_path(s, t), job, SRC[s]['epoch'], st))
    return out


def checks(targets):
    return [(k, v[0], v[1], v[2], v[3]) for k, v in CHECKS.items() if v[7] == 'always' or v[7] in targets]


def result_pkl(tag_, cfg, epoch):
    """Where adabn_eval.py writes result.pkl (--extra_tag = --eval_tag = tag; output keyed by the EVAL config)."""
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return REPO / 'output' / group / stem / tag_ / 'eval' / ('epoch_%d' % epoch) / tag_ / 'result.pkl'


def rule_a_rows(targets, kept=None):
    out = [[k, str(result_pkl(k, v[0], v[2])), 0, False] for k, v in CHECKS.items() if v[5]]
    for tg, cfg, job, epoch, st in rows(targets, kept):
        if '-on-pandaset64_' in tg:
            out.append([tg, str(result_pkl(tg, cfg, epoch)), 0, False])
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--rows', nargs='+', choices=list(TGT))
    g.add_argument('--checks', nargs='*', choices=list(TGT))
    g.add_argument('--rule_a_json', nargs='+', choices=list(TGT))
    ap.add_argument('--kept', nargs='*', choices=list(TGT), default=None, help='the kept targets of R1 (plan())')
    a = ap.parse_args()
    if a.rows:
        for r in rows(a.rows, a.kept):
            print('%s %s %d %d %s' % r)
    elif a.checks is not None:
        for r in checks(a.checks):
            print('%s %s %d %d %s' % r)
    else:
        print(json.dumps(rule_a_rows(a.rule_a_json, a.kept), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
