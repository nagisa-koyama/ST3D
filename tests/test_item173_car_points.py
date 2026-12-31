"""Item 173's car points: gaps of a box over its points, and the height of an earlier frame against the anchor's."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item173_car_points as m  # noqa: E402

BOX = np.array([12., 5., -1.0, 4.0, 1.8, 1.6, 0.7])


def car(roof, ground, n=400, seed=0):
    """Points of a roof and of the ground around, `roof` below the box top and `ground` below the box bottom, sensor frame."""
    r = np.random.default_rng(seed)
    a = np.stack([r.uniform(-1.5, 1.5, n), r.uniform(-0.55, 0.55, n), np.full(n, 0.8 - roof)], 1)
    b = np.stack([r.uniform(-2.5, 2.5, n), np.full(n, 1.6), np.full(n, -0.8 - ground)], 1)
    q, c, s = np.concatenate([a, b]), np.cos(BOX[6]), np.sin(BOX[6])
    return np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c, q[:, 2]], 1) + BOX[:3]


def test_gaps():
    top, bottom, over, n = m.gaps(m.to_box(m.near(car(0.05, 0.20), BOX), BOX), *BOX[3:6])
    assert top == pytest.approx(0.05, abs=1e-6) and bottom == pytest.approx(0.20, abs=1e-6) and over == 0 and n == 400
    assert m.gaps(m.to_box(car(-0.1, 0.2), BOX), *BOX[3:6])[2] == 1.0             # points above the box
    assert np.isnan(m.gaps(m.to_box(car(0.05, 0.2, n=4), BOX), *BOX[3:6])[:2]).all()


def test_displacement_of_an_earlier_frame():
    p = np.concatenate([car(0.05, 0.2), car(0.05 - 0.07, 0.2, seed=1), car(0.05 + 0.01, 0.2, seed=2)])      # 7 cm up, 1 cm down
    t = np.repeat([0., 0.05, 0.1], 800)
    d, a = m.displacement(m.to_box(p, BOX), t, *BOX[3:6])
    assert d == pytest.approx(0.03, abs=1e-6) and a == pytest.approx(0.04, abs=1e-6)
    assert np.isnan(m.displacement(m.to_box(p, BOX), np.zeros(len(t)), *BOX[3:6])).all()


def test_expected_error_has_the_sign_of_the_boxes():
    r = np.full(40, 15.)
    N = np.stack([r, r * 0 + 0.10, r * 0 + 0.30, r * 0, r, r * 0 + 0.12, r * 0 + 0.30, r * 0, r, r * 0, r * 0], 1)
    K = np.stack([r, r * 0 + 0.02, r * 0 + 0.25, r * 0, r], 1)
    e = m.report(N, K)['stack_10']                      # nuScenes' boxes stand 10 cm higher over the points at the top, 5 cm at the bottom
    assert e['top'] == pytest.approx(10) and e['bottom'] == pytest.approx(5) and e['centre'] == pytest.approx(7.5) and e['size'] == pytest.approx(5)
