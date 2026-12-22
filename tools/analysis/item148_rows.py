"""Item 148 (experiments_md 20261003_05 §5 item 148, design fixed 2026-12-22 22:47 JST): rows, configs, tags and records of
the P_s->N lattice term at a third seed (part A) and against a lattice at 2.0 deg (part B). Standard library only.

Rows: P (lattice, 28034 / 28279 + seed 668), L (equal-density control, 31539 / 31550 + seed 668), S2 (2.0 deg, seeds
666 / 667 / 668). Each epoch-115 checkpoint is scored on nuScenes val with its training config and on PandaSet-64 val with
the eval-only twin, `none` and `target` (analysis/adabn_eval.sh); PandaSet-64 under rule A by a CPU successor.

    python analysis/item148_rows.py --rows <P|L|S2> <seed> <job>   lines "tag cfg job epoch stats"
    python analysis/item148_rows.py --checks                         the procedure-check rows (seed 666 of P and L)
    python analysis/item148_rows.py --rule_a_json                    rows for pandaset_eval_protocols.py --rows_json
"""
import argparse
import json
import os
import sys

EPOCH = 115
NUS_CFG = {'P': 'cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml',
           'L': 'cfgs/da-ieee-access/centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml',
           'S2': 'cfgs/da-ieee-access-analysis/item148/centerpoint-item148-ringpattern-s200-pandaset2nuscenes.yaml'}
_TW = 'cfgs/da-ieee-access-analysis/factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-%s-on-spin.yaml'
# S2 and P differ only in the training block (DATA_CONFIG), which evaluation does not read: P's twin scores both.
P64_CFG = {'P': _TW % 'p', 'L': _TW % 'l', 'S2': _TW % 'p'}
TARGETS = ('nus', 'p64')
STATS = ('none', 'target')
OUTPUT = '/home/koyama/code/ST3D/output'
DATA = '/home/koyama/data/item148'

# Records of seeds 666 / 667 (Car BEV AP_R40, IoU 0.7). nuScenes: item 47 part B (adabn_eval none / target, 34802);
# PandaSet-64 rule A: items 34 / 37a (none) and 42a (target), /home/koyama/data/item42a/rule_a_iou_32414.json.
RECORD_JOBS = {('P', 666): 28034, ('P', 667): 28279, ('L', 666): 31539, ('L', 667): 31550}
RECORDS = {('P', 666, 'nus', 'none'): 33.9318, ('P', 666, 'nus', 'target'): 33.2780,
           ('P', 667, 'nus', 'none'): 34.2758, ('P', 667, 'nus', 'target'): 33.1466,
           ('L', 666, 'nus', 'none'): 27.8920, ('L', 666, 'nus', 'target'): 29.4469,
           ('L', 667, 'nus', 'none'): 27.7500, ('L', 667, 'nus', 'target'): 29.3650,
           ('P', 666, 'p64', 'none'): 26.36, ('P', 666, 'p64', 'target'): 73.04,
           ('P', 667, 'p64', 'none'): 29.13, ('P', 667, 'p64', 'target'): 73.02,
           ('L', 666, 'p64', 'none'): 62.22, ('L', 666, 'p64', 'target'): 78.08,
           ('L', 667, 'p64', 'none'): 64.20, ('L', 667, 'p64', 'target'): 78.10}
CHECKS = (('P', 666, 28034), ('L', 666, 31539))
TOL = 0.05


def cfg(row, tgt):
    return (NUS_CFG if tgt == 'nus' else P64_CFG)[row]


def tag(row, tgt, stats, seed, job, check=False):
    return '%s_%s_%s_%s_s%d_%d' % ('i148chk' if check else 'i148', row, tgt, stats, seed, job)


def parse_tag(t):
    """(check, row, tgt, stats, seed, job) of a tag, or None."""
    f = t.split('_')
    if len(f) != 6 or f[0] not in ('i148', 'i148chk') or f[1] not in NUS_CFG or f[2] not in TARGETS or f[3] not in STATS:
        return None
    return f[0] == 'i148chk', f[1], f[2], f[3], int(f[4][1:]), int(f[5])


def rows(row, seed, job, check=False):
    return [(tag(row, t, s, seed, job, check), cfg(row, t), job, EPOCH, s) for t in TARGETS for s in STATS]


def check_rows():
    return [r for row, seed, job in CHECKS for r in rows(row, seed, job, check=True)]


def result_pkl(t):
    """The result.pkl adabn_eval.sh writes for tag t (--extra_tag t --eval_tag t)."""
    _, row, tgt, _, _, _ = parse_tag(t)
    c = cfg(row, tgt)
    rel = os.path.splitext(c[len('cfgs/'):])[0]
    return os.path.join(OUTPUT, rel, t, 'eval', 'epoch_%d' % EPOCH, t, 'result.pkl')


def rule_a_rows(status_path=os.path.join(DATA, 'status.txt')):
    """[tag, result.pkl, device 0, cone False] for every PandaSet-64 tag that exited 0 (the last line of a tag wins)."""
    st = {}
    if os.path.exists(status_path):
        for ln in open(status_path):
            f = ln.split()
            if len(f) >= 2 and parse_tag(f[0]):
                st[f[0]] = f[1]
    return [[t, result_pkl(t), 0, False] for t in sorted(st) if st[t] == '0' and parse_tag(t)[2] == 'p64'
            and os.path.exists(result_pkl(t))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', nargs=3, metavar=('ROW', 'SEED', 'JOB'))
    ap.add_argument('--checks', action='store_true')
    ap.add_argument('--rule_a_json', action='store_true')
    a = ap.parse_args()
    if a.rule_a_json:
        json.dump(rule_a_rows(), sys.stdout, indent=1)
        return 0
    rs = check_rows() if a.checks else rows(a.rows[0], int(a.rows[1]), int(a.rows[2])) if a.rows else None
    if rs is None:
        ap.error('one of --rows, --checks, --rule_a_json')
    for r in rs:
        print(' '.join(str(x) for x in r))
    return 0


if __name__ == '__main__':
    sys.exit(main())
