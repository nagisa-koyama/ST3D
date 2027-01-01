"""Item 191 (experiments_md 20261003_05 §5 item 191), ANALYSIS, evaluation only: item 122 with the three SyncBN nuScenes detectors of item 41d.

Item 122 scored the one-GPU detectors (32373 / 32411 / 32434, 6 frames behind BatchNorm) on Pandar64, Lyft-64, Lyft-40 and PandarGT, item 113 the two-GPU ones with
per-GPU BatchNorm (25743 / 31818 / 32207, 3 frames). The detectors here (32428 / 32430 / 32432) train on two GPUs with SyncBN: 6 frames behind BatchNorm. install()
puts them into item 122's row table for this process, so that tags, paths, rule A and the reader's gates stay item 122's.

Parts:
  K  procedure check: 32428 on KITTI val, as saved 38.6487 and under AdaBN 59.3638 (32429), within 0.05;
  C  the code has changed since item 122: 32373 under AdaBN on Lyft-64 43.4629 and Pandar64 52.42 (39928 / 39929), within 0.05;
  B  the three detectors on the four targets, as saved and under AdaBN (24 evaluations).

    python3 analysis/item191_rows.py --rows K | C | B          python3 analysis/item191_rows.py --rule_a_json B C
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item122_rows as R  # noqa: E402

ONE_GPU = {666: 32373, 667: 32411, 668: 32434}
SYNC = {666: 32428, 667: 32430, 668: 32432}
CHECKS = [('C', 'bn1_' + t, 666, ONE_GPU[666], R.EPOCH, R.CTL[t], R.NUS, 'target') for t in ('l64', 'p64')]


def install():
    R.BN1_JOBS.update(SYNC); R.PARTS[:] = ['K', 'C', 'B']; R.ROWS[:] = R._rows() + CHECKS
    R.RECORDED.clear(); R.RECORDED.update({('K', 'bn1_kitti', 666, 'none'): (38.6487, 'log', '32429'), ('K', 'bn1_kitti', 666, 'target'): (59.3638, 'log', '32429'),
                                           ('C', 'bn1_l64', 666, 'target'): (43.4629, 'log', 'item 122, 39928'), ('C', 'bn1_p64', 666, 'target'): (52.42, 'rule A', 'item 122, 39929')})


if __name__ == '__main__':
    install(); R.main()
