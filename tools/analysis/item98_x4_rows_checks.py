"""Item 98's x4 rows built on rule-PB parents: config checks (experiments_md 20261003_05 §5 item 98; ANALYSIS). CPU, seconds;
from ST3D/tools inside the container:  python analysis/item98_x4_rows_checks.py

Rows (this session's user, 2026-12-06: phase 2's oracles and Waymo's P / L / C1 at seed 666, 1 GPU x 6):
  Waymo P   item98/iassd-x4-ringpattern-pb-waymo2nuscenes.yaml                   parent iassd-ringpattern-pb-waymo2nuscenes (30413)
  Waymo C1  item98/iassd-x4-global-toponly-recount-pb-waymo2nuscenes.yaml        parent iassd-global-toponly-recount-pb-waymo2nuscenes (30415)
  KITTI O   item98/iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml  parent ...-recount-pb-kitti2kitti-... (30429)

1. Each row resolves to its parent except MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST (and bookkeeping keys).
2. Each row's NPOINT_LIST equals the Waymo oracle's (38380) and W2's; each row's MODEL equals the x4 Waymo oracle's MODEL,
   except, for a row trained on another dataset (KITTI), the box coder's mean_size, which the family takes from the
   training split's own labels (check 1 pins it to the parent's).
3. Budgets as rule PB set them: P 16,384 / 28,672, C1 57,344 / 28,672, KITTI 20,480 / 20,480 (training / eval block, train
   and test); no sample_points_by_voxels step (rule PB item 5 is off for item 98).
4. Epochs and per-GPU batch: Waymo rows 7 epochs, KITTI 152, as the Waymo oracle and rule PB's K.
Exit 1 on any failure.
"""
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item97_checks as c  # noqa: E402  (load / plain / diff_keys / budget / check / FAILS)

P = 'cfgs/da-ieee-access-pointrcnn/'
A = 'cfgs/da-ieee-access-analysis/item98/'
NP = 'MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST'
X4_LIST = [[16384], [4096], [2048], [1024], [-1], [1024]]
ORACLE = A + 'iassd-x4-sourceonly-pb-waymo2nuscenes.yaml'
W2 = P + 'iassd-sourceonly-waymo2waymo-vox65k.yaml'
MS = 'POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size'
ROWS = [  # name, row, parent, (training budget, eval budget), epochs, MODEL keys allowed to differ from the Waymo oracle's
    ('Waymo P', A + 'iassd-x4-ringpattern-pb-waymo2nuscenes.yaml', P + 'iassd-ringpattern-pb-waymo2nuscenes.yaml',
     (16384, 28672), 7, []),
    ('Waymo C1', A + 'iassd-x4-global-toponly-recount-pb-waymo2nuscenes.yaml',
     P + 'iassd-global-toponly-recount-pb-waymo2nuscenes.yaml', (57344, 28672), 7, []),
    ('KITTI O', A + 'iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
     P + 'iassd-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml', (20480, 20480), 152, [MS]),
]


def steps(block):
    return [s['NAME'] for s in block.DATA_PROCESSOR]


def main():
    os.chdir(TOOLS)
    oracle, w2 = c.plain(c.load(ORACLE)), c.plain(c.load(W2))
    for name, row, parent, (b_tr, b_ev), epochs, allowed in ROWS:
        r, p = c.plain(c.load(row)), c.plain(c.load(parent))
        k = c.diff_keys(r, p)
        c.check(k == [NP], '1: %s = parent except %s (differences: %s)' % (name, NP, ', '.join(k)))
        lst = list(r.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST)
        c.check(lst == X4_LIST == list(oracle.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST)
                == list(w2.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST), '2: %s NPOINT_LIST %s = oracle\'s = W2\'s' % (name, lst))
        k = c.diff_keys(r.MODEL, oracle.MODEL)
        c.check(k == allowed, '2: %s MODEL = x4 Waymo oracle MODEL except %s (differences: %s)' % (name, allowed, ', '.join(k)))
        for blk_name, blk, want in (('DATA_CONFIG', r.DATA_CONFIG, b_tr), ('DATA_CONFIG_TAR', r.DATA_CONFIG_TAR, b_ev)):
            c.check(c.budget(blk) == {'train': want, 'test': want} and 'sample_points_by_voxels' not in steps(blk),
                    '3: %s %s budget %s, steps %s' % (name, blk_name, c.budget(blk), steps(blk)))
        c.check(r.OPTIMIZATION.NUM_EPOCHS == epochs and r.OPTIMIZATION.BATCH_SIZE_PER_GPU == oracle.OPTIMIZATION.BATCH_SIZE_PER_GPU,
                '4: %s epochs %s (want %d), BATCH_SIZE_PER_GPU %s' % (name, r.OPTIMIZATION.NUM_EPOCHS, epochs,
                                                                     r.OPTIMIZATION.BATCH_SIZE_PER_GPU))
    print('\n%d check(s) failed' % len(c.FAILS) if c.FAILS else '\nall item-98 x4 row config checks passed')
    return 1 if c.FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
