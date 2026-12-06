"""CPU tests for the helpers of tools/analysis/fig_example_clouds_dump.py (bug-prevention checklist: a new tool's
non-trivial helpers are tested before it runs on real data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[1] / 'tools' / 'analysis' / 'fig_example_clouds_dump.py'
_spec = importlib.util.spec_from_file_location('fig_example_clouds_dump', _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_match_values_returns_the_reference_value_of_each_query_point():
    rng = np.random.default_rng(0)
    ref = rng.uniform(-80, 80, size=(1000, 3)).astype(np.float32)
    vals = np.arange(1000)
    idx = rng.permutation(1000)[:300]
    assert np.array_equal(m.match_values(ref, vals, ref[idx]), vals[idx])


def test_match_values_raises_on_a_point_outside_the_reference():
    ref = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
    with pytest.raises(ValueError, match='1 of 2'):
        m.match_values(ref, np.array([7, 8]), np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.01]], np.float32))


def test_match_values_takes_the_smallest_value_of_coincident_points():
    ref = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], np.float32)
    assert list(m.match_values(ref, np.array([5, -1, 3]), ref[[0, 2]])) == [-1, 3]


def test_match_values_handles_negative_coordinates_and_rejects_out_of_range_ones():
    ref = np.array([[-300.0, -0.0005, -2.0], [0.0, 0.0, 0.0]], np.float32)
    assert list(m.match_values(ref, np.array([1, 2]), ref)) == [1, 2]
    with pytest.raises(ValueError, match='cannot be keyed'):
        m.point_keys(np.array([[600.0, 0.0, 0.0]]))


def test_first_frame_with_cars_applies_range_count_and_class_in_stride():
    def frame(rs, names, pts):
        b = np.zeros((len(rs), 7))
        b[:, 0] = rs
        return b, np.array(names), np.array(pts)
    good = frame([12, 15, 20, 25, 30, 39], ['car'] * 6, [50] * 6)
    near = frame([5, 15, 20, 25, 30, 39], ['car'] * 6, [50] * 6)          # one car under 10 m
    few = frame([12, 15, 20, 25, 30, 39], ['car'] * 6, [50] * 5 + [3])     # one car under min_pts
    ped = frame([12, 15, 20, 25, 30, 39], ['car'] * 5 + ['pedestrian'], [50] * 6)
    empty = (np.zeros((0, 7)), np.array([]), np.array([]))
    frames = [near, few, ped, empty, good, good]
    B, N, P = zip(*frames)
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=1) == 4
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=2) == 4
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=3) is None
    assert m.first_frame_with_cars(B, N, P, {'car'}, stride=1, min_cars=5) == 0
    assert m.first_frame_with_cars(B[:4], N[:4], P[:4], {'car'}, stride=1) is None
