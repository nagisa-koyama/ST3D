"""Item 146 (experiments_md 20261003_05 §5 item 146): is Waymo denser or sparser than Lyft-40, and at which parity depth?
(W->L_40 since 2026-12-22 ~02:45 JST, the user's choice; the L_40->W version ran once at ST3D 7c56499 as job 41735.)

ANALYSIS, CPU only. item 137's criterion and code unchanged (analysis/item137_direction_parity.py, the rule of the paper's
Appendix A as Section S-sec:s-rules states it): densities on the voxel input (each side's own SHIFT_COOR, x, y, z inside
POINT_CLOUD_RANGE) inside the region where the target is scored (Lyft-40: 360 deg), 13 bins of 5 m from 5 to 70 m, 100
strided Waymo TRAIN anchors of O2's block (TOP and side LiDARs as O2 trains on them; accumulated as item 137's W->L_64 when
sparser) against 200 strided Lyft-40 TRAIN frames of the twin's target block. Denser if one source frame reaches the target
in all 13 bins; otherwise sparser, with N* (smallest N with all 13 bins >= 1.00) and N_cap (largest N <= N* at which at most
10 of 100 source anchors exceed 150,000 voxels).

As in item 137, the run first passes its procedure check (KITTI and Waymo target histograms against the stored 2026-10-17
V1 rows) and its validation (W->N, P_s->N and both L->N platforms denser, computed here; N->K, N->W and P_s->P_f sparser,
stored). The new pair is NOT READ unless both pass.

    python3 analysis/item146_direction.py --out DIR [--anchors 100] [--frames 200] [--procs 8] [--smoke]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item137_direction_parity as M  # noqa: E402
import make_item146_configs as m146  # noqa: E402  (OUT_DIR / NAME only; nothing is built here)

TWIN = 'cfgs/da-ieee-access-analysis/item146/centerpoint-item146-%s.yaml' % m146.NAME
NEW = {'W->L_40 at %.2f' % m146.rule_g(): ('apply', ('cfg', TWIN, None), ('cfg', TWIN, 'TAR'), True)}


def pairs():
    keep = {k: v for k, v in M.PAIRS.items() if v[0] == 'validate denser'}
    assert len(keep) == 4, sorted(keep)
    return dict(keep, **NEW)


if __name__ == '__main__':
    M.PAIRS = pairs()
    M.main()
