"""Item 97 step 1's checks before the GPU evaluation (experiments_md 20261003_05 §5 item 97; bug_prevention_checklist rules
4, 8). CPU; a Slurm CPU job from ST3D/tools inside the container.

    python analysis/item97_checks.py [--frames 40] [--census JSON]

1. CONFIG: the eval twin (item97/iassd-pb-evalonly-on-waymo.yaml) resolves to the 16,384-point Waymo oracle twin of
   20261011_07 §11 (iassd-sourceonly-waymo2waymo.yaml, which scored 28131) except the budget values of DATA_CONFIG and
   DATA_CONFIG_TAR; its MODEL and CLASS_NAMES equal each row's training config's (the PB control, P and C1 configs), and its
   DATA_CONFIG equals the PB control's.
2. LOADER (rule 8): over `frames` strided Waymo val frames in evaluation mode, with the budget step removed from both
   (NUM_POINTS -1), the twin's DATA_CONFIG_TAR loader gives exactly the points, point order and labelled boxes of the
   16,384-point twin's.
3. BUDGET (with --census): the twin's DATA_CONFIG_TAR NUM_POINTS (both mode keys) equals the census' PB value, and the
   census is the eval block on the TRAIN split (not val); the file no longer says BUDGET PENDING.
Any failed check gives exit 1.
"""
import argparse
import contextlib
import copy
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: E402,F401

P = 'cfgs/da-ieee-access-pointrcnn/'
TWIN = 'cfgs/da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo.yaml'
OLD = P + 'iassd-sourceonly-waymo2waymo.yaml'
ROWS = {'O (control)': P + 'iassd-sourceonly-pb-waymo2nuscenes.yaml', 'P (h^lat)': P + 'iassd-ringpattern-pb-waymo2nuscenes.yaml',
        'C1 (h^den)': P + 'iassd-global-toponly-recount-pb-waymo2nuscenes.yaml'}
BOOK = ('TAG', 'EXP_GROUP_PATH', '_BASE_CONFIG_')
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def plain(c):
    c = copy.deepcopy(c)
    for k in BOOK:
        c.pop(k, None)
    for blk in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        if blk in c:
            c[blk].pop('_BASE_CONFIG_', None)
    return c


def diff_keys(a, b, pre=''):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(pre + k)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff_keys(a[k], b[k], pre + k + '.')
        elif a[k] != b[k]:
            out.append(pre + k)
    return out


def budget(block):
    steps = [s for s in block.DATA_PROCESSOR if s['NAME'] == 'sample_points']
    assert len(steps) == 1, steps
    return dict(steps[0]['NUM_POINTS'])


def without_budget(block):
    b = copy.deepcopy(block)
    for s in b.DATA_PROCESSOR:
        if s['NAME'] == 'sample_points':
            s['NUM_POINTS'] = {'train': -1, 'test': -1}
    return b


def configs():
    tw, old = plain(load(TWIN)), plain(load(OLD))
    keys = diff_keys(tw, old)
    check(set(keys) <= {'DATA_CONFIG.DATA_PROCESSOR', 'DATA_CONFIG_TAR.DATA_PROCESSOR'},
          '1: twin = the 16,384-point Waymo oracle twin except DATA_PROCESSOR lists (differences: %s)' % ', '.join(keys))
    for blk in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        a, b = without_budget(tw[blk]).DATA_PROCESSOR, without_budget(old[blk]).DATA_PROCESSOR
        check(list(a) == list(b), '1: %s processors equal but for the budget (twin %s, old %s)' % (
            blk, budget(tw[blk]), budget(old[blk])))
    for name, path in ROWS.items():
        r = plain(load(path))
        for k in ('MODEL', 'CLASS_NAMES'):
            check(r[k] == tw[k], '1: %s equals %s\'s (%s)' % (k, name, os.path.basename(path)))
    ctl = plain(load(ROWS['O (control)']))
    check(ctl.DATA_CONFIG == tw.DATA_CONFIG, '1: DATA_CONFIG equals the PB control\'s (budget %s)' % budget(ctl.DATA_CONFIG))
    return tw


def loaders(frames):
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    tw, old = load(TWIN), load(OLD)
    sets = []
    for c in (tw, old):
        blk = without_budget(c.DATA_CONFIG_TAR)
        with contextlib.redirect_stdout(io.StringIO()):
            ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                        logger=logger, training=False, model_ontology=c.get('ONTOLOGY'))
        sets.append(ds)
    check(len(sets[0]) == len(sets[1]), '2: %d / %d Waymo val frames' % (len(sets[0]), len(sets[1])))
    sel = np.unique(np.linspace(0, len(sets[0]) - 1, frames).astype(int))
    n = 0
    for i in sel:
        a, b = sets[0][int(i)], sets[1][int(i)]
        if not (np.array_equal(a['points'], b['points']) and np.array_equal(a['gt_boxes'], b['gt_boxes'])):
            check(False, '2: frame %d: points or boxes differ (%s, %s)' % (i, a['points'].shape, b['points'].shape))
            return
        n += a['points'].shape[0]
    check(True, '2: %d val frames, %d in-range points (mean %.0f): points, order and boxes identical' % (
        len(sel), n, n / len(sel)))


def census(path, tw):
    c = json.load(open(path))
    split, block, pb = c['split'], c['block'], c['summary']['pb_budget']
    print('    [report] census %s: %s, block %s, split %s, %s frames, n_in %s, PB value %s' % (
        path, c['built'], block, split, c['summary']['frames'], c['summary']['n_in'], pb), flush=True)
    check(split == 'train' and block == 'DATA_CONFIG_TAR' and c['cfg_file'] == TWIN,
          '3: census is the twin\'s eval block on the TRAIN split')
    b = budget(tw.DATA_CONFIG_TAR)
    check(pb is not None and b == {'train': int(pb), 'test': int(pb)}, '3: twin budget %s = census PB value %s' % (b, pb))
    check('BUDGET PENDING' not in open(TOOLS / TWIN).read(), '3: the config no longer says BUDGET PENDING')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--census', default=None)
    a = ap.parse_args()
    os.chdir(TOOLS)
    tw = configs()
    loaders(a.frames)
    if a.census:
        census(a.census, tw)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
