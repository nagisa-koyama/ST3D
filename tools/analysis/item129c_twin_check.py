"""Item 129 (c) (experiments_md 20261003_05 §5 item 129): checks of IA-SSD's seed-667 method-replication rows against their
seed-666 twins (W→N P 30413, W→N L 38634, P_s→N P 30445, P_s→N C1-analog 30447, P_s→N L 38635). ANALYSIS rows.

    python3 analysis/item129c_twin_check.py pre ROW            # in the container: the config resolved at HEAD, as train.py
                                                             # logs it, against the twin's logged configuration lines
    python3 analysis/item129c_twin_check.py post ROW NEW_JOB   # host python: the new row's training log against the twin's

`pre` (before submission): every configuration line train.py would log at HEAD (cfg_from_yaml_file, TAG and EXP_GROUP_PATH as
train.py sets them, `log_config_to_file`'s format) must equal the twin's logged lines; any difference is printed and the row
waits (exit 1).
`post` (item 118's twin check, with one addition for twins older than an argument): the argument dump differs from the twin's
only in seed, run name and extra tag; an argument the twin's dump lacks is LISTED with its value (the design: it must be at
its default, judged and recorded in T05); seed 667 with fix_random_seed; the global batch size equals the twin's; every
resolved configuration line equals the twin's; calibration lines (the L rows) within 2 % of the twin's points per frame.
Exit 1 on any problem. Tests: tests/test_item129c_twin_check.py.
"""
import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item118_read as R  # noqa: E402  (stdlib only)

LOGS = TOOLS / 'logs'
SEED = 667
C, A = 'cfgs/da-ieee-access-pointrcnn/', 'cfgs/da-ieee-access-analysis/item112/'
# row: (config, twin training job, epochs, twin's extra tag, twin's run name)
ROWS = {
    'W2N_P': (C + 'iassd-ringpattern-pb-waymo2nuscenes.yaml', 30413, 7, '20261024_iassd_pb_W2N_P',
              'iassd-ringpattern-pb-waymo2nuscenes'),
    'W2N_L': (A + 'iassd-latcount-pb-waymo2nuscenes.yaml', 38634, 7, '20261208_item112', 'i112_W_L_s666'),
    'PS_P': (C + 'iassd-ringpattern-pb-pandaset2nuscenes.yaml', 30445, 115, '20261024_iassd_pb_PS_P',
             'iassd-ringpattern-pb-pandaset2nuscenes'),
    'PS_C1': (C + 'iassd-global-fovcut-recount-pb-pandaset2nuscenes.yaml', 30447, 115, '20261024_iassd_pb_PS_C1',
              'iassd-global-fovcut-recount-pb-pandaset2nuscenes'),
    'PS_L': (A + 'iassd-latcount-pb-pandaset2nuscenes.yaml', 38635, 115, '20261208_item112', 'i112_P_L_s666'),
}


def log_lines(job):
    files = sorted(LOGS.glob('error_%d_*.txt' % job))
    if len(files) != 1:
        raise LookupError('%d error logs for job %d' % (len(files), job))
    return files[0].read_bytes().decode('utf-8', 'replace').replace('\r', '\n').split('\n')


def config_lines_at_head(cfg_file):
    """The configuration lines train.py logs for cfg_file, from the code at HEAD (container: pcdet and easydict)."""
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file, log_config_to_file
    import pcdet.config as pc
    cfg = EasyDict()
    cfg.ROOT_DIR = pc.cfg.ROOT_DIR
    cfg.LOCAL_RANK = 0
    cfg_from_yaml_file(cfg_file, cfg)
    cfg.TAG = Path(cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(cfg_file.split('/')[1:-1])
    out = []

    class L:
        @staticmethod
        def info(msg):
            out.extend(x.strip() for x in str(msg).split('\n') if x.strip())
    log_config_to_file(cfg, logger=L)
    return out


def line_diff(new, old):
    """Lines only in one of the two lists, in order: ([only new], [only old])."""
    sn, so = set(new), set(old)
    return [x for x in new if x not in so], [x for x in old if x not in sn]


def post_problems(new, old, seed=SEED):
    """(problems, listed): item 118's twin check, with arguments the twin's dump lacks listed, not failed."""
    a, b = new['args'], old['args']
    listed = ['%s %s' % (k, a[k]) for k in sorted(set(a) - set(b))]
    probs = []
    if a.get('seed') != str(seed) or a.get('fix_random_seed') != 'True':
        probs.append('seed %s, fix_random_seed %s (want %d, True)' % (a.get('seed'), a.get('fix_random_seed'), seed))
    diff = sorted(k for k in set(a) & set(b) if a[k] != b[k] and k not in R.MAY_DIFFER)
    diff += sorted(k for k in set(b) - set(a))
    if diff:
        probs.append('arguments differ from the twin: ' + ', '.join('%s %s / %s' % (k, a.get(k), b.get(k)) for k in diff))
    if new['batch'] is None or new['batch'] != old['batch']:
        probs.append('global batch size %s, twin %s' % (new['batch'], old['batch']))
    if not new['cfg'] or new['cfg'] != old['cfg']:
        n, o = line_diff(new['cfg'], old['cfg'])
        probs.append('resolved configuration differs from the twin (%d / %d lines; only new %s; only twin %s)' % (
            len(new['cfg']), len(old['cfg']), n[:3], o[:3]))
    if [c[:2] for c in new['cal']] != [c[:2] for c in old['cal']]:
        probs.append('calibration lines %s, twin %s' % (new['cal'], old['cal']))
    elif any(abs(x[2] - y[2]) > 0.02 * y[2] for x, y in zip(new['cal'], old['cal'])):
        probs.append('calibration points per frame %s, twin %s (over 2 %%)' % (new['cal'], old['cal']))
    return probs, listed


def cmd_pre(args):
    cfg_file, twin = ROWS[args.row][:2]
    old = R.setup(log_lines(twin))['cfg']
    new = config_lines_at_head(cfg_file)
    n, o = line_diff(new, old)
    print('%s: %s at HEAD, %d lines; twin %d logged %d lines' % (args.row, cfg_file, len(new), twin, len(old)))
    for x in n:
        print('  only at HEAD: %s' % x[:200])
    for x in o:
        print('  only in the twin: %s' % x[:200])
    same = not n and not o and new == old
    print('  -> %s' % ('identical' if same else 'DIFFERS'))
    return 0 if same else 1


def cmd_post(args):
    twin = ROWS[args.row][1]
    new, old = R.setup(log_lines(args.job)), R.setup(log_lines(twin))
    probs, listed = post_problems(new, old)
    print('%s: job %d against twin %d' % (args.row, args.job, twin))
    print('  arguments the twin lacks: %s' % (', '.join(listed) or 'none'))
    print('  calibration: %s (twin %s)' % (new['cal'], old['cal']))
    print('  -> %s' % ('PASS' if not probs else 'FAIL\n  ' + '\n  '.join(probs)))
    return 1 if probs else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('pre'); s.add_argument('row', choices=list(ROWS))
    s = sub.add_parser('post'); s.add_argument('row', choices=list(ROWS)); s.add_argument('job', type=int)
    args = p.parse_args()
    return {'pre': cmd_pre, 'post': cmd_post}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
