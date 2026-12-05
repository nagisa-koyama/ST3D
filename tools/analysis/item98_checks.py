"""Item 98 phase 1's config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU, seconds; from ST3D/tools inside
the container:  python analysis/item98_checks.py

1. The x4 Waymo oracle config resolves to rule PB's W->N control config (iassd-sourceonly-pb-waymo2nuscenes.yaml, 30417)
   except MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST (and bookkeeping keys).
2. The x4 Waymo-val twin resolves to item 97's twin except the same key.
3. Both NPOINT_LISTs equal W2's (iassd-sourceonly-waymo2waymo-vox65k.yaml, 28286), and every other MODEL key of the x4
   oracle equals W2's MODEL except none (W2 differs from the x1 family only in NPOINT_LIST).
4. The budgets: the oracle's DATA_CONFIG 180,224 and DATA_CONFIG_TAR 28,672 (rule PB), the twin's DATA_CONFIG_TAR 180,224
   (census 38335); no sample_points_by_voxels step anywhere (rule PB item 5 is off for item 98).
Exit 1 on any failure.
"""
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item97_checks as c  # noqa: E402  (load / plain / diff_keys / budget / check / FAILS)

P = 'cfgs/da-ieee-access-pointrcnn/'
A = 'cfgs/da-ieee-access-analysis/'
X4 = A + 'item98/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml'
X4_TWIN = A + 'item98/iassd-x4-pb-evalonly-on-waymo.yaml'
CONTROL = P + 'iassd-sourceonly-pb-waymo2nuscenes.yaml'
TWIN97 = A + 'item97/iassd-pb-evalonly-on-waymo.yaml'
W2 = P + 'iassd-sourceonly-waymo2waymo-vox65k.yaml'
NP = 'MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST'
X4_LIST = [[16384], [4096], [2048], [1024], [-1], [1024]]


def steps(block):
    return [s['NAME'] for s in block.DATA_PROCESSOR]


def main():
    os.chdir(TOOLS)
    x4, ctl, tw, tw97, w2 = (c.plain(c.load(p)) for p in (X4, CONTROL, X4_TWIN, TWIN97, W2))
    k = c.diff_keys(x4, ctl)
    c.check(k == [NP], '1: x4 oracle = PB control except %s (differences: %s)' % (NP, ', '.join(k)))
    k = c.diff_keys(tw, tw97)
    c.check(k == [NP], '2: x4 twin = item 97 twin except %s (differences: %s)' % (NP, ', '.join(k)))
    for name, cfg in (('oracle', x4), ('twin', tw)):
        c.check(list(cfg.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == X4_LIST == list(w2.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST),
                '3: %s NPOINT_LIST %s = W2\'s' % (name, list(cfg.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST)))
    k = c.diff_keys(x4.MODEL, w2.MODEL)
    c.check(k == [], '3: x4 oracle MODEL = W2 MODEL (differences: %s)' % ', '.join(k))
    for name, blk, want in (('oracle DATA_CONFIG', x4.DATA_CONFIG, 180224), ('oracle DATA_CONFIG_TAR', x4.DATA_CONFIG_TAR, 28672),
                            ('twin DATA_CONFIG_TAR', tw.DATA_CONFIG_TAR, 180224)):
        c.check(c.budget(blk) == {'train': want, 'test': want} and 'sample_points_by_voxels' not in steps(blk),
                '4: %s budget %s, steps %s' % (name, c.budget(blk), steps(blk)))
    print('\n%d check(s) failed' % len(c.FAILS) if c.FAILS else '\nall item-98 phase-1 config checks passed')
    return 1 if c.FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
