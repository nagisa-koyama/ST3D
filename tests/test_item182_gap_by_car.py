"""Item 182: the per-car credits sum to the area under the interpolated curve, and the car attributes are what their names say."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item182_waymo_gap_by_car as M


def test_credit_is_the_interpolated_precision():
    s = np.array([.9, .8, .7, .6]); tp = np.array([True, False, True, False])
    c = M.interpolated_credit(s, tp, 4)
    assert np.allclose(c, [1.0, 0.0, 2 / 3, 0.0])


def test_order_of_the_detections_does_not_matter():
    rng = np.random.default_rng(0); s = rng.permutation(200) / 200.; tp = rng.random(200) < .5; p = rng.permutation(200)
    assert np.allclose(M.interpolated_credit(s, tp, 150)[p], M.interpolated_credit(s[p], tp[p], 150))


def test_area_is_close_to_r40_and_perfect_is_100():
    rng = np.random.default_rng(1); s = rng.random(5000); tp = rng.random(5000) < s
    assert abs(100 * M.interpolated_credit(s, tp, 4000).sum() / 4000 - M.ap_r40(s, tp, 4000)) < 1.5
    assert M.ap_r40(np.array([.9, .8]), np.array([True, True]), 2) == 100.0


def test_attributes():
    b = np.array([[10, 0, 1, 4, 2, 2, 0], [10, 3, 1, 4, 2, 2, np.pi / 2], [0, 40, 3, 5, 2, 2, np.pi / 2]], np.float32)
    a = M.attributes(b, np.array([5, 6, 7]))
    assert np.allclose(a[0, :5], [10, 5, 4, 0, 3], atol=1e-5) and a[0, 5] < 1
    assert a[1, 5] > 60 and a[2, 5] < 1 and abs(a[2, 3] - 2) < 1e-5
    assert M.attributes(b[:1], np.array([5])).shape == (1, 6)
