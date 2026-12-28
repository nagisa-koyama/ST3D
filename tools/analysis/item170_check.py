"""Item 170 (experiments_md 20261003_05 §5 item 170): checks of P_s->N's source-only IA-SSD detector against the scan-pattern run
of the same seed (42813 / 42814). ANALYSIS rows.

    python3 analysis/item170_check.py pre SEED          # in the container: the config resolved at HEAD against the twin's log
    python3 analysis/item170_check.py post SEED NEW_JOB # host python: the new row's training log against the twin's

The declared differences, and nothing else: the twin's RING_PATTERN lines are absent, the training block's sample_points
budget is 114,688 instead of 24,576, and the bookkeeping lines of item 156's check plus the two dataset-file pointers that a
full config file logs and a child of one does not (BLOCK_POINTERS). `post` lists the number of loader processes (`workers`, a
speed setting) when it differs. Exit 1 on any problem.
Tests: tests/test_item170_configs.py.
"""
import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item118_read as R  # noqa: E402  (stdlib only)
import item129c_twin_check as C  # noqa: E402  (stdlib only at import)
import item156_check as K  # noqa: E402  (stdlib only)

CFG = 'cfgs/da-ieee-access-analysis/item170/iassd-sourceonly-pb-pandaset2nuscenes.yaml'
OLD_BUDGET, NEW_BUDGET = 24576, 114688
TWINS = {666: 42813, 667: 42814}
RING = 'cfg.DATA_CONFIG.RING_PATTERN'
BLOCK_POINTERS = ('cfg.DATA_CONFIG._BASE_CONFIG_: cfgs/da-ieee-access/da_pandaset_dataset.yaml',
                  'cfg.DATA_CONFIG_TAR._BASE_CONFIG_: cfgs/da-ieee-access/da_nuscenes_dataset.yaml')
N_RING = 5                       # the edict line and its four keys


def without_ring_pattern(twin_lines):
    ring = [x for x in twin_lines if x.startswith(RING)]
    assert len(ring) == N_RING, 'the twin logs %d RING_PATTERN lines, expected %d' % (len(ring), N_RING)
    return [x for x in twin_lines if not x.startswith(RING)]


def without_block_pointers(new_lines):
    return [x for x in new_lines if x not in BLOCK_POINTERS]


def pre_problems(new_lines, twin_lines):
    return K.config_problems(without_block_pointers(new_lines), without_ring_pattern(twin_lines), OLD_BUDGET, NEW_BUDGET)


def post_problems(new, old, seed):
    a, b = dict(new['args']), dict(old['args'])
    w = (a.pop('workers', None), b.pop('workers', None))
    probs, listed = K.post_problems(dict(new, args=a, cfg=without_block_pointers(new['cfg'])),
                                    dict(old, args=b, cfg=without_ring_pattern(old['cfg'])), seed, OLD_BUDGET, NEW_BUDGET)
    return probs, listed + (['workers %s (twin %s)' % w] if w[0] != w[1] else [])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['pre', 'post']); p.add_argument('seed', type=int, choices=[666, 667])
    p.add_argument('job', type=int, nargs='?')
    a = p.parse_args()
    twin = TWINS[a.seed]
    old = R.setup(C.log_lines(twin))
    if a.cmd == 'pre':
        new = C.config_lines_at_head(CFG)
        n, o = pre_problems(new, old['cfg'])
        print('s%d: %s at HEAD, %d lines; twin %d logged %d lines' % (a.seed, CFG, len(new), twin, len(old['cfg'])))
        for x in n:
            print('  only at HEAD: %s' % x[:200])
        for x in o:
            print('  only in the twin: %s' % x[:200])
        ok = not n and not o
        print('  -> %s' % ('as declared' if ok else 'DIFFERS'))
        return 0 if ok else 1
    probs, listed = post_problems(R.setup(C.log_lines(a.job)), old, a.seed)
    print('s%d: job %d against twin %d' % (a.seed, a.job, twin))
    print('  arguments the twin lacks: %s' % (', '.join(listed) or 'none'))
    print('  -> %s' % ('PASS' if not probs else 'FAIL\n  ' + '\n  '.join(probs)))
    return 1 if probs else 0


if __name__ == '__main__':
    sys.exit(main())
