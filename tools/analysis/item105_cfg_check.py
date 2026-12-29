"""experiments_md 20261003_05 §5 item 105: resolve a config as train.py does and diff its logged form against a run's logged
config (the cfg.* lines of its log_train_*.txt), in order and with key order ignored.

    python analysis/item105_cfg_check.py <cfg> <run log_train_*.txt>      (from ST3D/tools, inside the container)
    python analysis/item105_cfg_check.py all                              (the three item 105 checks)

`all` runs: the procdepth N->K teacher config against 27468 (o3l96a3p) and 29354 (dladrdz3); the item 105 student config against
27566 (2tjw5vuv). Expected: MAX_SWEEPS, the student's two cut lines and bookkeeping (_BASE_CONFIG_, TAG, N008's _BASE_CONFIG_
line); against 29354 also DATA_CONFIG_TAR and the order of the two source datasets. Prints only; decides nothing.
"""
import difflib
import io
import logging
import sys

sys.path.insert(0, '.')
import _init_path  # noqa: F401
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file, log_config_to_file


def resolved_lines(path):
    c = EasyDict()
    c.ROOT_DIR = '/home/koyama/code/ST3D'
    c.LOCAL_RANK = 0
    cfg_from_yaml_file(path, c)
    c.TAG = path.split('/')[-1][:-5]
    c.EXP_GROUP_PATH = '/'.join(path.split('/')[1:-1])
    buf = io.StringIO()
    lg = logging.getLogger('cfgdiff_%s' % path)
    lg.setLevel(logging.INFO)
    h = logging.StreamHandler(buf)
    h.setFormatter(logging.Formatter('%(message)s'))
    lg.addHandler(h)
    log_config_to_file(c, logger=lg)
    return [l for l in buf.getvalue().splitlines() if l.startswith('cfg.')]


def logged_lines(path):
    out, take_next = [], False
    for raw in open(path, errors='replace'):
        line = raw.rstrip('\n')
        if take_next:
            out.append(line); take_next = False; continue
        if 'config.py 10  INFO]' in line:
            take_next = True; continue
        if 'config.py 13  INFO]' in line:
            out.append(line.split('INFO]  ', 1)[1])
    return [l for l in out if l.startswith('cfg.')]


W = '/home/koyama/data/wandb/'
ALL = [
    ('cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml',
     W + 'run-20261006_004144-o3l96a3p/files/log_train_20261006-004147.txt', '27468'),
    ('cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml',
     W + 'run-20261017_221151-dladrdz3/files/log_train_20261017-221154.txt', '29354'),
    ('cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2kitti.yaml',
     W + 'run-20261006_223005-2tjw5vuv/files/log_train_20261006-223008.txt', '27566'),
]


def compare(cfg_path, log_path, name):
    a = resolved_lines(cfg_path)
    b = logged_lines(log_path)
    print('##### %s against %s (%s): %d resolved lines, %d logged' % (cfg_path, name, log_path, len(a), len(b)))
    print('--- ordered diff (- logged, + resolved) ---')
    for d in difflib.unified_diff(b, a, lineterm='', n=0):
        if not d.startswith(('---', '+++')):
            print(d)
    print('--- sorted diff (key order ignored) ---')
    for d in difflib.unified_diff(sorted(b), sorted(a), lineterm='', n=0):
        if not d.startswith(('---', '+++', '@@')):
            print(d)


if sys.argv[1] == 'all':
    for c, l, n in ALL:
        compare(c, l, n)
else:
    compare(sys.argv[1], sys.argv[2], sys.argv[2])
