"""Item 91's checks before any GPU row (experiments_md 20261003_05 §5 item 91: KITTI's third seed, 668, for the lattice
and density terms). CPU; a Slurm job from ST3D/tools inside the container.

    python analysis/item91_checks.py

For each new row (O, P, L), the config resolved at the live checkout, logged the way train.py logs it (cfg.* lines), must
equal the cfg.* lines in the log of its seed-667 run: O 31817, P 32284, L 32290. ROOT_DIR and LOCAL_RANK are left out.
The reused density row C1 at seed 668 (32099) is checked the same way against 31948 from the two logs. Any difference
fails (exit 1).
"""
import glob
import logging
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: E402,F401

ROWS = {'O': ('cfgs/da-ieee-access/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml', 31817),
        'P': ('cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-p-pattern.yaml', 32284),
        'L': ('cfgs/da-ieee-access-analysis/factorswap-s2/centerpoint-factorswap-s2-l-latcount.yaml', 32290)}
REUSED = (32099, 31948)
SKIP = ('cfg.ROOT_DIR:', 'cfg.LOCAL_RANK:')
LINE = re.compile(r'INFO\]\s+(cfg\.\S+: .*)$')


def logged(job):
    out = []
    for f in sorted(glob.glob(str(TOOLS / 'logs' / f'error_{job}_*.txt'))):
        for line in open(f, errors='replace').read().replace('\r', '\n').splitlines():
            m = LINE.search(line)
            if m and not m.group(1).startswith(SKIP):
                out.append(m.group(1).rstrip())
    return out


class Grab(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def resolved(path):
    import contextlib
    import io
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file, log_config_to_file
    cfg = EasyDict(ROOT_DIR='x', LOCAL_RANK=0)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg_from_yaml_file(path, cfg)
    cfg.TAG = Path(path).stem
    cfg.EXP_GROUP_PATH = '/'.join(path.split('/')[1:-1])
    lg = logging.getLogger('item91'); lg.setLevel(logging.INFO); lg.handlers = []; g = Grab(); lg.addHandler(g)
    log_config_to_file(cfg, logger=lg)
    return [x.rstrip() for x in g.lines if re.match(r'cfg\.\S+: ', x) and not x.startswith(SKIP)]


def compare(name, a, b):
    sa, sb = set(a), set(b)
    ok = sa == sb and len(a) == len(b)
    print('  [%s] %s: %d / %d lines%s' % ('ok' if ok else 'FAIL', name, len(a), len(b), '' if ok else ', differ:'))
    for x in sorted(sa - sb):
        print('      new only: %s' % x[:220])
    for x in sorted(sb - sa):
        print('      old only: %s' % x[:220])
    return ok


def main():
    import os
    os.chdir(TOOLS)
    fails = 0
    print('== resolved configs at the live checkout against the seed-667 runs\' logged configs')
    for k, (path, job) in ROWS.items():
        old = logged(job)
        if not old:
            print('  [FAIL] %s: no cfg lines in the log of %d' % (k, job)); fails += 1; continue
        fails += not compare('%s (%s) vs %d' % (k, path, job), resolved(path), old)
    print('== the reused density row')
    fails += not compare('C1 32099 vs 31948 (both logs)', logged(REUSED[0]), logged(REUSED[1]))
    print('\n%d check(s) failed' % fails if fails else '\nall checks passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
