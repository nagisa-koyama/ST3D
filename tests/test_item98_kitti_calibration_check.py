"""Item 98 (experiments_md T05 §5 item 98): the pure functions of tools/analysis/item98_kitti_calibration_check.py, which
measures the x4 KITTI rows' thinning against the CenterPoint cells' derivation files and the IA-SSD view. Each function
is checked on an input it must accept and on one it must reject (bug_prevention_checklist rule 9)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_kitti_calibration_check as m  # noqa: E402


def test_sa_layers_budget_below_layer_one_takes_every_row():
    # 4,096 rows holding 2,738 distinct points (P's census median): layers 1 (16,384) and 2 (4,096) take every row,
    # so 1,358 centres are copies in both.
    assert m.sa_layers(4096, 2738) == [(4096, 1358), (4096, 1358)]
    # The oracle: 20,480 rows, 19,188 distinct: D-FPS picks 16,384 distinct, then 4,096 distinct.
    assert m.sa_layers(20480, 19188) == [(16384, 0), (4096, 0)]
    # 20,480 rows holding only 10,000 distinct: D-FPS takes the 10,000 first, then 6,384 copies; layer 2 distinct.
    assert m.sa_layers(20480, 10000) == [(16384, 6384), (4096, 0)]
    # A frame above the budget is subsampled: distinct is capped at the budget.
    assert m.sa_layers(4096, 4435) == [(4096, 0), (4096, 0)]
    # Wrong: the padding check's formula max(0, npoint - distinct) assumes 16,384 centres; here there are 4,096 rows.
    assert m.sa_layers(4096, 2738)[0] != (16384, 16384 - 2738)


def test_sa_layers_exact_npoint():
    # rows == npoint is the "no downsampling" branch (<=), not D-FPS.
    assert m.sa_layers(16384, 16000) == [(16384, 384), (4096, 0)]


def test_ratio_band_accepts_and_rejects():
    p = [100, 200, 300, 0.5]
    tot, bins, bad, ok = m.ratio_band([105, 190, 310, 5], p, (0.8, 1.25), 0.01)
    assert ok and not bad and [b for b, _ in bins] == [0, 1, 2]     # bin 3 holds < 1 % of P, not judged
    tot, bins, bad, ok = m.ratio_band([105, 140, 310, 5], p, (0.8, 1.25), 0.01)
    assert [b for b, _ in bad] == [1] and ok                         # one bin at 0.70
    tot, bins, bad, ok = m.ratio_band([60, 120, 180, 0], p, (0.9, 1.1), 0.01)
    assert not ok and pytest.approx(tot, rel=1e-6) == 360 / 600.5


def test_rel_bins():
    want = [100.0, 50.0, 0.2, 0.0]
    assert m.rel_bins([103, 51, 9, 4], want, 0.05, 0.01) == []
    assert [b for b, _, _ in m.rel_bins([103, 44, 9, 4], want, 0.05, 0.01)] == [1]
    assert [b for b, _, _ in m.rel_bins([110, 50, 0.2, 0], want, 0.05, 0.01)] == [0]


def test_derived_rate_as_kitti_pattern_count_rates():
    full, kept = np.array([1000.0, 500.0, 0.0, 10.0]), np.array([150.0, 70.0, 0.0, 30.0])
    assert m.derived_rate(full, kept) == [0.15, 0.14, 1.0, 1.0]       # empty bin -> 1, capped at 1
    assert m.derived_rate(full, kept) != [0.15, 0.14, 0.0, 3.0]


def test_strided_as_compute_range_histogram():
    # point_calibration.compute_range_histogram: step = max(1, n // frames), range(0, n, step), first `frames` of them.
    assert m.strided(3712, 1000) == list(range(0, 3712, 3))[:1000]
    assert len(m.strided(3712, 1000)) == 1000 and m.strided(3712, 1000)[-1] == 2997
    assert m.strided(10, 1000) == list(range(10))
