"""Item 98 (experiments_md T05 §5 item 98): the pure functions of the x4 PandarGT rows' calibration and identity check
(tools/analysis/item98_pandargt_calibration_check.py). Each must reject a wrong input (bug_prevention_checklist rule 9): a
point outside the cone or behind the sensor, a bin off its band, a dropped or reordered row, an identity form that thins.
The checks on real data run in the CPU job (38579)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_pandargt_calibration_check as m  # noqa: E402


def test_cone_is_item73s():
    xy = np.array([[10.0, 0.0], [10.0, 5.0], [10.0, 6.0], [-10.0, 0.0], [10.0, -5.7], [0.0, 1.0]])
    # atan(0.5) = 26.6 deg in; atan(0.6) = 31.0 deg out; behind the sensor out; -29.7 deg in; +90 deg out
    assert m.in_cone(xy).tolist() == [True, True, False, False, True, False]


def test_cone_hist_counts_in_range_and_cone():
    pcr = [-75.2, -75.2, -2.0, 75.2, 75.2, 4.0]
    pts = np.array([[5.0, 0.0, 0.0], [15.0, 1.0, 0.0], [15.0, 1.0, 5.0], [-15.0, 0.0, 0.0], [80.0, 0.0, 0.0]])
    h = m.cone_hist(pts, pcr, [0, 10, 20, 1000])
    assert h.tolist() == [1, 1, 0]          # z above range, behind, beyond range: not counted


def test_rel_bins():
    want = [100.0, 50.0, 0.5, 0.0]
    assert m.rel_bins([100.0, 51.0, 5.0, 3.0], want, 0.03) == []          # bin 2 holds < 1 %, bin 3 none
    bad = m.rel_bins([100.0, 53.0, 0.5, 0.0], want, 0.03)
    assert [b for b, _, _ in bad] == [1]


def test_rows_kept_whole():
    o = np.arange(12, dtype=np.float32).reshape(4, 3)
    assert m.rows_kept_whole(o, o[[0, 2, 3]])
    assert not m.rows_kept_whole(o, o[[2, 0]])                          # reordered
    s = o[[0, 2]].copy(); s[1, 2] += 1e-3
    assert not m.rows_kept_whole(o, s)                                  # a changed value
    assert not m.rows_kept_whole(o[:2], o)                              # more rows than the source


def test_identity_swap_forms():
    rk = {'EDGES': [0, 10, 1000], 'RATE': [0.44, 0.03]}
    assert m.identity_swap('RANGE_KEEP', rk) == {'RANGE_KEEP': {'EDGES': [0, 10, 1000], 'RATE': [1.0, 1.0]}}
    assert rk['RATE'] == [0.44, 0.03], 'the row\'s own values are not modified'
    lt = {'ORIGIN': [1.2, 0.0, 1.9], 'EL0': -30.67, 'EL_STEP': 1.33, 'N_LINES': 32, 'AZ_RES': 0.332, 'TOL': 0.15}
    assert m.identity_swap('LATTICE_THIN', lt)['LATTICE_THIN']['KEEP_ALL'] is True
    assert m.identity_swap('LATTICE_COUNT', dict(lt, EDGES=[0, 1000]))['LATTICE_COUNT']['FULL'] is True
    with pytest.raises(ValueError):
        m.identity_swap('PITCH_DEG', {})


def test_identity_forms_keep_every_point():
    """The identity forms through lattice_swap itself: every point kept; the real values thin."""
    sys.path.insert(0, str(ROOT))
    ls = pytest.importorskip('pcdet.datasets.lattice_swap')
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(2, 60, 2000), rng.uniform(-20, 20, 2000), rng.uniform(-1, 3, 2000), rng.uniform(0, 1, 2000)]
    lt = {'ORIGIN': [1.2202, -0.0013, 1.8727], 'EL0': -30.67, 'EL_STEP': 1.33, 'N_LINES': 32, 'AZ_RES': 0.332, 'TOL': 0.15}
    swaps = {'RANGE_KEEP': {'EDGES': [0, 10, 20, 1000], 'RATE': [0.44, 0.03, 0.02]}, 'LATTICE_THIN': lt,
             'LATTICE_COUNT': dict(lt, EDGES=[0, 10, 20, 1000])}
    for key, sub in swaps.items():
        ident = m.identity_swap(key, sub)
        assert len(ls.apply_points(pts, key, ident, 'frame_7')) == len(pts), key
        assert len(ls.apply_points(pts, key, {key: sub}, 'frame_7')) < len(pts), key


def test_density_frames_are_item73s():
    f = m.density_frames(4880, 2, 40)
    assert len(f) == 2461 and f[0] == 0 and f[-1] == 4879      # stats.json: 2,461 frames of 4,880
    # item73_checks.strided: int(4879 k / 9), truncated
    assert m.strided10(4880, 10) == [0, 542, 1084, 1626, 2168, 2710, 3252, 3794, 4336, 4879]
