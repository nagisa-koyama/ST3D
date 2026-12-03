"""Item 93's config checks before any GPU row (experiments_md 20261003_05 §5 item 93: the per-factor remedies stacked;
ANALYSIS). CPU; run from ST3D/tools inside the container.

    python analysis/item93_checks.py [--cuts-final]

Check 1 of the design. Each new config, resolved at the live checkout and logged the way train.py logs it (cfg.* lines),
is compared with the cfg.* lines in its reference job's log. A difference passes only if its key is on that row's allowed
list: the LayerNorm swap (MODEL.NORM_SWAP, SELF_TRAIN.MODEL_TEACHER.NORM_SWAP), bookkeeping (TAG, EXP_GROUP_PATH, any
_BASE_CONFIG_), and the row's own declared exceptions (GBlobs on the N->W student; DSNorm and the AdaBN teacher on the L->N
student; the cut lines on every student). The N->W evaluation twin of T_acc is also compared with T_acc itself, where only
DATA_CONFIG_TAR may differ. Every NORM_SWAP must be {TYPE: layer}, and each student must swap its teacher too.
With --cuts-final, a student whose file still carries the "CUTS PENDING" marker fails. Exit 1 on any failure.
"""
import glob
import logging
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
D = 'cfgs/da-ieee-access-analysis/item93/'
BOOK = ('cfg.TAG:', 'cfg.EXP_GROUP_PATH:')
SWAP = ('cfg.MODEL.NORM_SWAP.', 'cfg.SELF_TRAIN.MODEL_TEACHER.NORM_SWAP.')
CUTS = ('cfg.SELF_TRAIN.SCORE_THRESH:', 'cfg.SELF_TRAIN.NEG_THRESH:')
# name: (config, reference job, extra allowed key prefixes, is a student)
ROWS = {
    't_acc': (D + 'centerpoint-item93-t-accum-nuscenes2kitti.yaml', 27468, (), False),
    't_acc_waymo_twin': (D + 'centerpoint-item93-t-accum-nuscenes2waymo.yaml', 27590, (), False),
    't_w2n': (D + 'centerpoint-item93-t-ringpattern-waymo2nuscenes.yaml', 27807, (), False),
    't_p2n': (D + 'centerpoint-item93-t-ringpattern-pandaset2nuscenes.yaml', 28034, (), False),
    't_f2s': (D + 'centerpoint-item93-t-conecorr-flash2spin.yaml', 29330, (), False),
    't_s2f': (D + 'centerpoint-item93-t-accum-spin2flash.yaml', 29327, (), False),
    's_n2k': (D + 'centerpoint-item93-s-accum-st3d-nuscenes2kitti.yaml', 27566, CUTS, True),
    's_n2w': (D + 'centerpoint-item93-s-accum-st3d-nuscenes2waymo.yaml', 27704,
              CUTS + ('cfg.MODEL.VFE.', 'cfg.SELF_TRAIN.MODEL_TEACHER.VFE.'), True),
    's_w2n': (D + 'centerpoint-item93-s-ringpattern-st3d-waymo2nuscenes.yaml', 29334, CUTS, True),
    's_p2n': (D + 'centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml', 30230, CUTS, True),
    's_l2n': (D + 'centerpoint-item93-s-st3d-lyft2nuscenes.yaml', 27594,
              CUTS + ('cfg.SELF_TRAIN.DSNORM:', 'cfg.SELF_TRAIN.TEACHER_ADABN.'), True),
}
SKIP = ('cfg.ROOT_DIR:', 'cfg.LOCAL_RANK:')
LINE = re.compile(r'INFO\]\s+(cfg\.\S+: .*)$')


def logged(job, logdir=None):
    out = []
    d = Path(logdir) if logdir else TOOLS / 'logs'
    for f in sorted(glob.glob(str(d / f'error_{job}_*.txt'))):
        for line in open(f, errors='replace').read().replace('\r', '\n').splitlines():
            m = LINE.search(line)
            if m and not m.group(1).startswith(SKIP):
                out.append(m.group(1).rstrip())
    return sorted(set(out))


class Grab(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def resolved(path):
    import contextlib
    import io
    sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
    import _init_path  # noqa: F401
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file, log_config_to_file
    cfg = EasyDict(ROOT_DIR='x', LOCAL_RANK=0)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg_from_yaml_file(path, cfg)
    cfg.TAG = Path(path).stem
    cfg.EXP_GROUP_PATH = '/'.join(path.split('/')[1:-1])
    lg = logging.getLogger('item93'); lg.setLevel(logging.INFO); lg.handlers = []; g = Grab(); lg.addHandler(g)
    log_config_to_file(cfg, logger=lg)
    return sorted(set(x.rstrip() for x in g.lines if re.match(r'cfg\.\S+: ', x) and not x.startswith(SKIP)))


def key(line):
    return line.split(': ', 1)[0] + ':'


def allowed(line, extra):
    k = key(line)
    return (k.startswith(BOOK) or k.startswith(SWAP) or k.split(':')[0].endswith('_BASE_CONFIG_')
            or k.startswith(tuple(extra)))


def classify(new, old, extra):
    """Lines in only one of the two configs, split into allowed and not allowed."""
    sn, so = set(new), set(old)
    diff = [('new only', x) for x in sorted(sn - so)] + [('old only', x) for x in sorted(so - sn)]
    ok = [(w, x) for w, x in diff if allowed(x, extra)]
    bad = [(w, x) for w, x in diff if not allowed(x, extra)]
    return ok, bad


def swap_problems(new, student):
    p = []
    if 'cfg.MODEL.NORM_SWAP.TYPE: layer' not in new:
        p.append('MODEL.NORM_SWAP.TYPE is not layer')
    if student and 'cfg.SELF_TRAIN.MODEL_TEACHER.NORM_SWAP.TYPE: layer' not in new:
        p.append('SELF_TRAIN.MODEL_TEACHER.NORM_SWAP.TYPE is not layer')
    if [x for x in new if 'NORM_SWAP.' in x and not x.endswith('NORM_SWAP.TYPE: layer')]:
        p.append('NORM_SWAP carries keys other than TYPE: layer')
    return p


def report(name, n_new, n_old, ok, bad, extra_problems=()):
    good = not bad and not extra_problems
    print('  [%s] %s: %d / %d lines, %d allowed differences%s' % ('ok' if good else 'FAIL', name, n_new, n_old, len(ok),
                                                               '' if good else ', NOT ALLOWED:'))
    for w, x in ok:
        print('      allowed  %s: %s' % (w, x[:200]))
    for w, x in bad:
        print('      FAIL     %s: %s' % (w, x[:200]))
    for x in extra_problems:
        print('      FAIL     %s' % x)
    return good


def main(argv):
    import os
    os.chdir(TOOLS)
    cuts_final = '--cuts-final' in argv
    fails = 0
    print('== check 1: each new config against its reference job\'s logged config')
    res = {}
    for name, (path, job, extra, student) in ROWS.items():
        new, old = resolved(path), logged(job)
        res[name] = new
        if not old:
            print('  [FAIL] %s: no cfg lines in the log of %d' % (name, job)); fails += 1; continue
        ok, bad = classify(new, old, extra)
        extra_p = swap_problems(new, student)
        if student and cuts_final and 'CUTS PENDING' in open(path).read():
            extra_p.append('cuts still pending in %s' % path)
        fails += not report('%s (%s against %d)' % (name, Path(path).name, job), len(new), len(old), ok, bad, extra_p)
    print('== the Waymo evaluation twin against T_acc: only DATA_CONFIG_TAR may differ')
    ok, bad = classify(res['t_acc_waymo_twin'], res['t_acc'], ('cfg.DATA_CONFIG_TAR.',))
    fails += not report('t_acc_waymo_twin against t_acc', len(res['t_acc_waymo_twin']), len(res['t_acc']), ok, bad)
    print('ALL ITEM-93 CONFIG CHECKS PASSED' if not fails else '%d CHECK(S) FAILED' % fails)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
