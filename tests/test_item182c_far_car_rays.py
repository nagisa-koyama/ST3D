"""Item 182c: the ray classes, the ray-box test and the holes that the paper's missing-return rate counts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item182c_far_car_rays as M

N = np.nan


def test_counted_holes_need_agreeing_neighbours_and_short_runs():
    g = np.array([[50, N, N, 50.4, 80, N, 50, N, N, N, N, N, 50, 50]])
    assert np.flatnonzero(M.counted_holes(g)[0]).tolist() == [1, 2]
    assert np.flatnonzero(M.counted_holes(np.array([[N, 50, 50, 50, N]]))[0]).tolist() == [0, 4]      # wraps


def test_ray_box():
    d = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0]], float); ok, lo, hi = M.ray_box(d, [50, 0, 0, 4, 2, 1.5, 0])
    assert ok.tolist() == [True, False, False] and np.allclose((lo[0], hi[0]), (48, 52))
    ok, lo, hi = M.ray_box(d, [50, 0, 0, 4, 2, 1.5, np.pi / 2]); assert np.allclose((lo[0], hi[0]), (49, 51))


def test_classes():
    r = np.array([49, N, 60, 30, 47.8]); box_in = np.array([True, False, False, False, False])
    assert M.classify(r, box_in, np.full(5, 48.), np.full(5, 52.)).tolist() == [M.HIT, M.NONE, M.BEHIND, M.OCC, M.NEAR]


def test_car_rays_on_a_synthetic_scan():
    az = np.radians(np.arange(-3, 3, .25)); el = np.radians([-0.5, 0.5]); A, E = np.meshgrid(az, el)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], 2); box = np.array([50, 0, 0, 4, 2, 1.5, 0.])
    ok, lo, _ = M.ray_box(d.reshape(-1, 3), box); r = np.where(ok, lo, 90.).reshape(A.shape); r[0, np.flatnonzero(ok.reshape(A.shape)[0])[-1]] = N
    q = M.car_rays(d, r, d * r[..., None], M.counted_holes(r), box)
    assert len(q) == ok.sum() and (q[:, 2] == M.NONE).sum() == 1 and (q[:, 2] == M.HIT).sum() == ok.sum() - 1
    assert q[q[:, 2] == M.NONE, 5].sum() == 0 and q[:, 4].min() == 0 and q[:, 4].max() == 1            # an end of the car is not counted
