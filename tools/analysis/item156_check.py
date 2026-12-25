"""Item 156 (experiments_md 20261003_05 §5 item 156): checks of IA-SSD's scan-pattern runs at their control's point budget
(W->N 20,480, P_s->N 24,576) against the scan-pattern row of the same seed (30413 / 40092, 30445 / 40094). ANALYSIS rows.

    python3 analysis/item156_check.py pre ROW SEED          # in the container: the config resolved at HEAD, as train.py logs
                                                            # it, against the twin's logged configuration lines
    python3 analysis/item156_check.py post ROW SEED NEW_JOB # host python: the new row's training log against the twin's

The declared differences, and nothing else: the training block's sample_points budget (in the one logged line
`cfg.DATA_CONFIG.DATA_PROCESSOR`), and the bookkeeping lines `cfg._BASE_CONFIG_`, `cfg.TAG`, `cfg.EXP_GROUP_PATH`. `post`
also allows the arguments item 129 (c)'s check allows (seed, run name, extra tag) plus `cfg_file`; an argument the twin's dump
lacks is LISTED with its value (it must be at its default). Exit 1 on any problem. Tests: tests/test_item156_check.py.
"""
import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item118_read as R  # noqa: E402  (stdlib only)
import item129c_twin_check as C  # noqa: E402  (stdlib only at import)

A = 'cfgs/da-ieee-access-analysis/item156/'
A160 = 'cfgs/da-ieee-access-analysis/item160/'
# row: (config, old budget, new budget, epochs, {seed: twin training job})
ROWS = {
    'W2N': (A + 'iassd-ringpattern-pb20480-waymo2nuscenes.yaml', 16384, 20480, 7, {666: 30413, 667: 40092}),
    'PS': (A + 'iassd-ringpattern-pb24576-pandaset2nuscenes.yaml', 20480, 24576, 115, {666: 30445, 667: 40094}),
    # item 160b: the same change on Table 3's own (x4 network) scan-pattern runs
    'X4W': (A160 + 'iassd-x4-ringpattern-pb20480-waymo2nuscenes.yaml', 16384, 20480, 7, {666: 38482, 667: 39299}),
    'X4P64': (A160 + 'iassd-x4-ringpattern-pb24576-pandaset2nuscenes.yaml', 20480, 24576, 115, {666: 38612, 667: 39301}),
}
ORDER = 'same lines in another order'
# Item 160b's configs set DATA_CONFIG on a base that sets MODEL first, so the child lists its own block first. Single source,
# no DATA_CONFIGS, and a list (the processor's order) is one logged line, so the order of the lines has no runtime reader.
ORDER_OK = ('X4W', 'X4P64')
BOOKKEEPING = ('cfg._BASE_CONFIG_:', 'cfg.TAG:', 'cfg.EXP_GROUP_PATH:')
ARGS_MAY_DIFFER = {'run_name', 'extra_tag', 'cfg_file'}


def budget_text(n):
    return "'NUM_POINTS': {'train': %d, 'test': %d}" % (n, n)


def normalise_twin(lines, old, new):
    """The twin's config lines with the declared budget change applied and the bookkeeping lines removed."""
    out = []
    for x in lines:
        if x.startswith(BOOKKEEPING):
            continue
        if x.startswith('cfg.DATA_CONFIG.DATA_PROCESSOR:'):
            assert x.count(budget_text(old)) == 1, 'twin line holds budget %d once: %s' % (old, x[:200])
            x = x.replace(budget_text(old), budget_text(new))
        out.append(x)
    return out


def config_problems(new_lines, twin_lines, old, new):
    """Differences beyond the declared ones: ([only new], [only twin]), empty when the configs agree."""
    if not any(x.startswith('cfg.DATA_CONFIG.DATA_PROCESSOR:') and budget_text(new) in x for x in new_lines):
        return (['no DATA_CONFIG.DATA_PROCESSOR line with budget %d' % new], [])
    a = [x for x in new_lines if not x.startswith(BOOKKEEPING)]
    b = normalise_twin(twin_lines, old, new)
    n, o = C.line_diff(a, b)
    if not n and not o and a != b:
        return ([ORDER], [])
    return n, o


def split_order(problems, order_ok):
    """(problems, order_differs): for the rows in ORDER_OK the same lines in another order are listed, not a problem."""
    if order_ok and problems == ([ORDER], []):
        return ([], []), True
    return problems, False


def post_problems(new, old, seed, old_budget, new_budget, order_ok=False):
    """(problems, listed) for the new row's parsed training log against its twin's."""
    a, b = new['args'], old['args']
    listed = ['%s %s' % (k, a[k]) for k in sorted(set(a) - set(b))]
    probs = []
    if a.get('seed') != str(seed) or b.get('seed') != str(seed) or a.get('fix_random_seed') != 'True':
        probs.append('seed %s / twin %s, fix_random_seed %s (want %d, True)' % (a.get('seed'), b.get('seed'),
                                                                                a.get('fix_random_seed'), seed))
    diff = sorted(k for k in set(a) & set(b) if a[k] != b[k] and k not in ARGS_MAY_DIFFER | {'seed'})
    diff += sorted(k for k in set(b) - set(a))
    if diff:
        probs.append('arguments differ from the twin: ' + ', '.join('%s %s / %s' % (k, a.get(k), b.get(k)) for k in diff))
    if new['batch'] is None or new['batch'] != old['batch']:
        probs.append('global batch size %s, twin %s' % (new['batch'], old['batch']))
    (n, o), other = split_order(config_problems(new['cfg'], old['cfg'], old_budget, new_budget), order_ok)
    if other:
        listed.append(ORDER)
    if n or o:
        probs.append('configuration beyond the declared change: only new %s; only twin %s' % (n[:3], o[:3]))
    return probs, listed


def cmd_pre(args):
    cfg_file, old_b, new_b, _, twins = ROWS[args.row]
    twin = twins[args.seed]
    old = R.setup(C.log_lines(twin))['cfg']
    new = C.config_lines_at_head(cfg_file)
    (n, o), other = split_order(config_problems(new, old, old_b, new_b), args.row in ORDER_OK)
    if other:
        print('  %s: listed, no runtime reader' % ORDER)
    print('%s s%d: %s at HEAD, %d lines; twin %d logged %d lines' % (args.row, args.seed, cfg_file, len(new), twin, len(old)))
    for x in n:
        print('  only at HEAD: %s' % x[:200])
    for x in o:
        print('  only in the twin: %s' % x[:200])
    ok = not n and not o
    print('  -> %s' % ('as declared' if ok else 'DIFFERS'))
    return 0 if ok else 1


def cmd_post(args):
    _, old_b, new_b, _, twins = ROWS[args.row]
    twin = twins[args.seed]
    new, old = R.setup(C.log_lines(args.job)), R.setup(C.log_lines(twin))
    probs, listed = post_problems(new, old, args.seed, old_b, new_b, args.row in ORDER_OK)
    print('%s s%d: job %d against twin %d' % (args.row, args.seed, args.job, twin))
    print('  arguments the twin lacks: %s' % (', '.join(listed) or 'none'))
    print('  -> %s' % ('PASS' if not probs else 'FAIL\n  ' + '\n  '.join(probs)))
    return 1 if probs else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('pre'); s.add_argument('row', choices=list(ROWS)); s.add_argument('seed', type=int, choices=[666, 667])
    s = sub.add_parser('post'); s.add_argument('row', choices=list(ROWS)); s.add_argument('seed', type=int, choices=[666, 667])
    s.add_argument('job', type=int)
    args = p.parse_args()
    return {'pre': cmd_pre, 'post': cmd_post}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
