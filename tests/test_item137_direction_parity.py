"""Item 137 C (experiments_md 20261003_05 §5 item 137): the direction check's pieces on synthetic clouds."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import depth_sensitivity_parity_curve as dsp  # noqa: E402
import item137_direction_parity as m  # noqa: E402

GEO = dict(pcr=np.array([-75.2, -75.2, -2, 75.2, 75.2, 4.0]), shift=np.zeros(3), voxel_size=np.array([0.1, 0.1, 0.15]),
           cap=150000)


def ring_cloud(per_bin, z=0.0, az_deg=0.0):
    """per_bin[i] points at the centre of 5-m bin i (bins 0-14), all at one azimuth."""
    pts = []
    for i, n in enumerate(per_bin):
        r = 5.0 * i + 2.5
        a = np.radians(az_deg)
        pts += [[r * np.cos(a), r * np.sin(a), z, 0.0]] * int(n)
    return np.array(pts, np.float32).reshape(-1, 4)


def snap(points, geo=GEO, fov=m.FOV360):
    return dsp.target_hist(points, geo, np.array([1.0, 0]), np.array([0, 1.0]), fov)


def test_bins_and_band():
    assert len(dsp.EDGES) == 16 and dsp.EDGES[1] == 5.0 and dsp.EDGES[-2] == 70.0
    h = snap(ring_cloud([1] * 15))['V1']
    assert h[dsp.BAND].tolist() == [1.0] * 13 and h[0] == 1.0


def test_shift_then_range_cut():
    # z = -3 lies below the range's -2 before the shift and inside it after a 1.75 shift
    p = ring_cloud([0, 4] + [0] * 13, z=-3.0)
    assert snap(p)['V1'].sum() == 0
    g = dict(GEO, shift=np.array([0, 0, 1.75]))
    assert snap(p, g)['V1'][1] == 4


def test_wedge_excludes_points_outside():
    p = np.vstack([ring_cloud([0, 3] + [0] * 13, az_deg=0.0), ring_cloud([0, 5] + [0] * 13, az_deg=90.0)])
    assert snap(p, fov=(-45.0, 45.0))['V1'][1] == 3
    assert snap(p)['V1'][1] == 8


def curve_of(src_counts_by_n, tar_counts, grid, nvox=None):
    """src_counts_by_n: {N: per-bin counts} identical for every anchor; nvox: {N: list of per-anchor voxel counts}."""
    tar = [snap(ring_cloud(tar_counts))] * 3
    anchors = []
    for a in range(10):
        s = {}
        for n in grid:
            d = snap(ring_cloud(src_counts_by_n[n]))
            if nvox is not None:
                d['nvox'] = float(nvox[n][a])
            s[n] = d
        anchors.append(s)
    return dsp.curve(anchors, tar, 'V1', grid, GEO['cap'])


def test_classify_denser_and_sparser():
    t = [10] * 15
    assert m.classify(curve_of({1: [20] * 15}, t, [1])) == 'denser'
    assert m.classify(curve_of({1: [10] * 15}, t, [1])) == 'denser'          # ratio 1.00 counts
    short = [20] * 15; short[13] = 9                                         # 65-70 m bin short
    assert m.classify(curve_of({1: short}, t, [1])) == 'sparser'
    near = [20] * 15; near[1] = 9                                            # 5-10 m bin short
    assert m.classify(curve_of({1: near}, t, [1])) == 'sparser'
    bin0 = [20] * 15; bin0[0] = 0; bin0[14] = 0                              # outside 5-70 m: ignored
    assert m.classify(curve_of({1: bin0}, t, [1])) == 'denser'


def test_depth_and_cap():
    t = [10] * 15
    src = {1: [5] * 15, 2: [10] * 15, 3: [15] * 15}
    c = curve_of(src, t, [1, 2, 3])
    assert c['N_star'] == 2 and c['N_cap'] == 2 and m.classify(c) == 'sparser'
    # at N = 2, 2 of 10 anchors exceed the cap (> 10 %): the cap falls back to N = 1
    nv = {1: [1000] * 10, 2: [200000] * 2 + [1000] * 8, 3: [200000] * 10}
    c = curve_of(src, t, [1, 2, 3], nv)
    assert c['N_star'] == 2 and c['N_cap'] == 1
    # exactly 1 of 10 (10 %) is allowed
    nv[2] = [200000] + [1000] * 9
    assert curve_of(src, t, [1, 2, 3], nv)['N_cap'] == 2


def test_validation_names_and_failures():
    ok = {'W->N (27807)': 'denser', 'P_s->N (28034)': 'denser', 'L->N, Lyft-40 platform (39988)': 'denser',
          'L->N, Lyft-64 platform (39988)': 'denser', 'N->K, n008': 'sparser', 'N->K, n015': 'sparser',
          'N->W, n008': 'sparser', 'N->W, n015': 'sparser', 'P_s->P_f': 'sparser'}
    assert set(ok) == {k for k, v in m.PAIRS.items() if v[0] == 'validate denser'} | set(m.STORED_SPARSER)
    assert m.validation(ok)['passed']
    bad = dict(ok, **{'W->N (27807)': 'sparser', 'P_s->P_f': 'denser'})
    v = m.validation(bad)
    assert not v['passed'] and set(v['failed']) == {'W->N (27807)', 'P_s->P_f'}


def test_waymo_chain_uses_anchor_frame_and_stops_at_gap(monkeypatch):
    pts = {k: np.array([[1.0, 0, 0, 0.5]], np.float32) for k in range(10)}
    monkeypatch.setattr(m, 'waymo_points', lambda d, seq, idx: pts[idx].copy())
    poses = {}
    for k in (5, 6, 7):                                  # frame 4 missing: a gap
        T = np.eye(4); T[0, 3] = float(k)                # vehicle moves +1 m in x per frame
        poses[k] = T
    out = list(m.waymo_clouds(None, 's', 7, 10, poses))
    assert len(out) == 3                                 # 7, 6, 5, then the gap
    xs = [float(q[0, 0]) for q in out]
    assert xs == [1.0, 0.0, -1.0]                        # earlier frames lie behind the anchor
    assert len(list(m.waymo_clouds(None, 's', 7, 1, poses))) == 1


def test_lyft_sweeps_remove_ego_and_transform(tmp_path):
    key = np.array([[0.5, 0.2, 0, 1, 0], [10, 0, 0, 1, 0]], np.float32)       # ego point kept in the keyframe
    swp = np.array([[0.5, 0.2, 0, 1, 0], [1.4, 0.9, 0, 1, 0], [10, 0, 0, 1, 0], [1.6, 0, 0, 1, 0]], np.float32)
    key.tofile(tmp_path / 'k.bin'); swp.tofile(tmp_path / 's.bin')
    tm = np.eye(4); tm[1, 3] = 2.0
    info = dict(lidar_path='k.bin', sweeps=[dict(lidar_path='s.bin', transform_matrix=tm)] * 3)
    out = list(m.lyft_clouds(tmp_path, info, 2))
    assert len(out) == 2 and len(out[0]) == 2
    np.testing.assert_allclose(out[1][:, :2], [[10.0, 2.0], [1.6, 2.0]], rtol=1e-6)  # two ego points dropped, +2 m in y
    assert len(list(m.lyft_clouds(tmp_path, info, 10))) == 4                  # only the stored sweeps


def test_pairs_cover_the_request():
    new = {k for k, v in m.PAIRS.items() if v[0] == 'apply'}
    assert new == {'L_40->N at 1.75', 'L_64->N at 2.10', 'L_40->L_64', 'W->K', 'W->L_64'}
    assert all(v[3] for k, v in m.PAIRS.items() if v[0] == 'apply')
    assert not any(v[3] for k, v in m.PAIRS.items() if v[0] != 'apply')
    assert {v[0] for v in m.PAIRS.values()} == {'validate denser', 'apply'}


@pytest.mark.parametrize('name,shift', [('L_40->N at 1.75', 1.75), ('L_64->N at 2.10', 2.10), ('L_40->L_64', 1.92),
                                        ('W->K', 1.75), ('W->L_64', 1.74)])
def test_new_pairs_use_rule_g_target_heights(name, shift, monkeypatch):
    monkeypatch.chdir(m.TOOLS)
    tb = m.block(m.PAIRS[name][2])
    assert tb['SHIFT_COOR'] == [0.0, 0.0, shift]
