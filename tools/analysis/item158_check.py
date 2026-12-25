"""Item 158 (experiments_md 20261003_05 §5 item 158; referee B's R8): checks of the N->K runs trained WITHOUT object scaling
against the reference row of the same seed (S0: 25743 / 31818; A0: 29354 / 38428, the seed-667 run that 38469 resumed).
ANALYSIS rows.

    python3 analysis/item158_check.py pre ROW SEED          # in the container: the config resolved at HEAD, as train.py logs
                                                            # it, against the reference's logged configuration lines
    python3 analysis/item158_check.py post ROW SEED NEW_JOB # host python: the new row's training log against the reference's

The declared differences, and nothing else: `random_object_scaling` appended to the DISABLE_AUG_LIST of every source block
(the logged lines `cfg.DATA_CONFIG.DATA_AUGMENTOR.DISABLE_AUG_LIST` or `cfg.DATA_CONFIGS.<block>.DATA_AUGMENTOR.
DISABLE_AUG_LIST`), and the bookkeeping lines `cfg._BASE_CONFIG_` (top-level or nested: no runtime code reads them),
`cfg.TAG`, `cfg.EXP_GROUP_PATH`. A child that sets a key inside a block lists that key first in the block, so the lines may
come in another order INSIDE a block; the order of the blocks themselves (DATA_CONFIGS order = dataset order) and every
line's value must not change. `post` also allows the
run name, extra tag and config file to differ; an argument the reference's dump lacks is LISTED with its value (it must be at
its default; 25743 predates the logged `seed`, whose default was 666), and `sync_bn` must read False in both. Exit 1 on any
problem. Tests: tests/test_item158_check.py.
"""
import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item118_read as R  # noqa: E402  (stdlib only)
import item129c_twin_check as C  # noqa: E402  (stdlib only at import)

A = 'cfgs/da-ieee-access-analysis/item158/'
# row: (config, source blocks as logged, {seed: reference training job}, seeds that pass --ddp_sampler_seed)
ROWS = {
    'S0': (A + 'centerpoint-item158-s0-sourceonly-noscale-nuscenes.yaml', ('DATA_CONFIG',), {666: 25743, 667: 31818}, ()),
    'A0': (A + 'centerpoint-item158-a0-accum-procdepth-noscale-nuscenes2waymo.yaml',
           ('DATA_CONFIGS.NUSCENES_N008', 'DATA_CONFIGS.NUSCENES_N015'), {666: 29354, 667: 38428}, (667,)),
}
BOOKKEEPING = ('cfg._BASE_CONFIG_:', 'cfg.TAG:', 'cfg.EXP_GROUP_PATH:')


def bookkeeping(line):
    return line.startswith(BOOKKEEPING) or (line.startswith('cfg.') and line.split(':')[0].endswith('._BASE_CONFIG_'))


def block_order(lines):
    """First-appearance order of the top-level keys and of the DATA_CONFIGS blocks (the multi-source dataset order)."""
    out = []
    for x in lines:
        key = x.split(':')[0].split(' = ')[0].split('.')
        names = [key[1]] if len(key) >= 2 else []
        if len(key) >= 3 and key[1] == 'DATA_CONFIGS':
            names.append('DATA_CONFIGS.' + key[2])
        out += [n for n in names if n not in out]
    return out


ARGS_MAY_DIFFER = {'run_name', 'extra_tag', 'cfg_file', 'tcp_port'}   # tcp_port: the launcher draws a free port per start
OLD = "['normalize_object_size', 'random_object_rotation']"
NEW = "['normalize_object_size', 'random_object_rotation', 'random_object_scaling']"


def disable_prefix(block):
    return 'cfg.%s.DATA_AUGMENTOR.DISABLE_AUG_LIST:' % block


def normalise_reference(lines, blocks):
    """The reference's config lines with the declared change applied and the bookkeeping lines removed."""
    out, seen = [], set()
    for x in lines:
        if bookkeeping(x):
            continue
        for b in blocks:
            if x.startswith(disable_prefix(b)):
                assert x == '%s %s' % (disable_prefix(b), OLD), 'reference line is not the default list: %s' % x[:200]
                x = '%s %s' % (disable_prefix(b), NEW)
                seen.add(b)
        out.append(x)
    assert seen == set(blocks), 'reference lacks a DISABLE_AUG_LIST line for %s' % sorted(set(blocks) - seen)
    return out


def config_problems(new_lines, ref_lines, blocks):
    """Differences beyond the declared ones: ([only new], [only reference]), empty when the configs agree."""
    missing = [b for b in blocks if '%s %s' % (disable_prefix(b), NEW) not in new_lines]
    if missing:
        return (['no disabled-scaling line for %s' % ', '.join(missing)], [])
    a = [x for x in new_lines if not bookkeeping(x)]
    b = normalise_reference(ref_lines, blocks)
    n, o = C.line_diff(a, b)
    if not n and not o and (sorted(a) != sorted(b) or block_order(a) != block_order(b)):
        return (['same lines, but repeated lines or the blocks in another order'], [])
    return n, o


def post_problems(new, ref, seed, blocks, sampler_seed):
    """(problems, listed) for the new row's parsed training log against its reference's."""
    a, b = new['args'], ref['args']
    listed = ['%s %s' % (k, a[k]) for k in sorted(set(a) - set(b))]
    probs = []
    if a.get('seed') != str(seed) or b.get('seed', '666') != str(seed) or a.get('fix_random_seed') != 'True':
        probs.append('seed %s / reference %s, fix_random_seed %s (want %d, True)' % (
            a.get('seed'), b.get('seed'), a.get('fix_random_seed'), seed))
    if a.get('sync_bn') != 'False' or b.get('sync_bn') != 'False':
        probs.append('sync_bn %s / reference %s (want False, as the reference)' % (a.get('sync_bn'), b.get('sync_bn')))
    want = 'True' if sampler_seed else 'False'
    if a.get('ddp_sampler_seed') != want or b.get('ddp_sampler_seed', 'False') != want:
        probs.append('ddp_sampler_seed %s / reference %s (want %s)' % (a.get('ddp_sampler_seed'), b.get('ddp_sampler_seed'), want))
    diff = sorted(k for k in set(a) & set(b) if a[k] != b[k] and k not in ARGS_MAY_DIFFER | {'seed'})
    diff += sorted(k for k in set(b) - set(a))
    if diff:
        probs.append('arguments differ from the reference: ' + ', '.join('%s %s / %s' % (k, a.get(k), b.get(k)) for k in diff))
    if new['batch'] is None or new['batch'] != ref['batch']:
        probs.append('global batch size %s, reference %s' % (new['batch'], ref['batch']))
    n, o = config_problems(new['cfg'], ref['cfg'], blocks)
    if n or o:
        probs.append('configuration beyond the declared change: only new %s; only reference %s' % (n[:3], o[:3]))
    return probs, listed


def cmd_pre(args):
    cfg_file, blocks, refs, _ = ROWS[args.row]
    ref = refs[args.seed]
    old = R.setup(C.log_lines(ref))['cfg']
    new = C.config_lines_at_head(cfg_file)
    n, o = config_problems(new, old, blocks)
    print('%s s%d: %s at HEAD, %d lines; reference %d logged %d lines' % (args.row, args.seed, cfg_file, len(new), ref, len(old)))
    for x in n:
        print('  only at HEAD: %s' % x[:200])
    for x in o:
        print('  only in the reference: %s' % x[:200])
    ok = not n and not o
    print('  -> %s' % ('as declared' if ok else 'DIFFERS'))
    return 0 if ok else 1


def cmd_post(args):
    _, blocks, refs, sampler = ROWS[args.row]
    ref = refs[args.seed]
    new, old = R.setup(C.log_lines(args.job)), R.setup(C.log_lines(ref))
    probs, listed = post_problems(new, old, args.seed, blocks, args.seed in sampler)
    print('%s s%d: job %d against reference %d' % (args.row, args.seed, args.job, ref))
    print('  arguments the reference lacks: %s' % (', '.join(listed) or 'none'))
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
