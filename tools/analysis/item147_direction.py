"""Item 147 R1 (experiments_md 20261003_05 §5 item 147): is each source denser or sparser than each other target?

ANALYSIS, CPU only. item 137's criterion and code (analysis/item137_direction_parity.py, the rule of the paper's Appendix A as
Section S-sec:s-rules states it), unchanged except that Pandar64 can now be the target (360 deg, its TRAIN frames drawn as
the source side draws them): densities on the voxel input (each side's own SHIFT_COOR, x, y, z inside POINT_CLOUD_RANGE)
inside the region where the target is scored (KITTI: the camera wedge; Waymo, PandaSet-64, Lyft-64, Lyft-40: 360 deg), 13 bins
of 5 m from 5 to 70 m, 100 source TRAIN anchors against 200 target TRAIN frames, each pair through item 147's twin (the
source detector's training block, the target's usual block at rule G). "Denser" if one source frame reaches the target in all
13 bins, otherwise "sparser". Only N = 1 is computed: the direction is all item 147 needs.

Sixteen pairs: sources Waymo, Lyft-40, Lyft-64, PandaSet-64 (the one-GPU and two-GPU detectors of a source share its training
block); targets KITTI, Waymo, PandaSet-64, Lyft-64, Lyft-40; a dataset is never its own target. As in items 137 / 146, the run
first passes its procedure check (KITTI and Waymo target histograms against the stored 2026-10-17 V1 rows) and its validation
(W->N, P_s->N and both L->N platforms denser, computed here; N->K, N->W and P_s->P_f sparser, stored). The sixteen pairs are
NOT READ unless both pass.

    python3 analysis/item147_direction.py --out DIR [--anchors 100] [--frames 200] [--procs 8] [--smoke]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item137_direction_parity as M  # noqa: E402
import item147_rows as R  # noqa: E402

REP = {'waymo': 'W1', 'lyft40': 'L40', 'lyft64': 'L64', 'pandaset64': 'P2'}    # whose twin holds the source block


def new_pairs():
    out = {}
    for d, t in R.direction_pairs():
        s = REP[d]
        twin = R.twin_path(s, t)
        name = R.SRC[s]['block'][-1] if R.SRC[s]['block'][0] == 'DATA_CONFIGS' else None
        out[R.direction_name(d, t)] = ('apply', ('cfg', twin, name), ('cfg', twin, 'TAR'), False)
    return out


def pairs():
    keep = {k: v for k, v in M.PAIRS.items() if v[0] == 'validate denser'}
    assert len(keep) == 4, sorted(keep)
    new = new_pairs()
    assert len(new) == 16, sorted(new)
    return dict(keep, **new)


if __name__ == '__main__':
    M.PAIRS = pairs()
    M.main()
