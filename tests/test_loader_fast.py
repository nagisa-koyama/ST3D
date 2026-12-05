"""The exact loader speed-ups (pcdet/datasets/loader_fast.py) must return what the original code returns, bit for bit.

experiments_md 20261205_02 (user 2026-12-05 「プロファイリングして高速化すれば実験効率があがる」; 2026-12-06 「既定で有効にする」):
- augmentor_utils._scale_pre_object_sorted against _scale_pre_object_full_scan (the original scale_pre_object) on
  synthetic scenes: many boxes, touching boxes, scales below and above 1, float32 / float64, NaN points. Compared: the
  returned points and gt_boxes, the CALLER's arrays afterwards (both functions write in place up to the first enlarged
  box), whether the returned points are the caller's array object, and the random state afterwards.
- scale_pre_object dispatches to the sorted path only at or above SORTED_SCALE_MIN_POINTS and only when enabled.
- loader_fast.read_bins against one-by-one np.fromfile, order kept, in a forked child too.
- NuScenesDataset.get_sweep(raw=...) against get_sweep reading the file itself.
Real configs (>= 40 frames, every output array): tools/analysis/loader_identity.py.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pcdet.datasets import loader_fast  # noqa: E402
from pcdet.datasets.augmentor import augmentor_utils as au  # noqa: E402


def _scene(rng, t):
    nb = int(rng.integers(1, 30))
    boxes = np.c_[rng.uniform(-40, 40, (nb, 2)), rng.uniform(-1, 1, nb), rng.uniform(0.5, 5, (nb, 3)),
                  rng.uniform(-np.pi, np.pi, nb)]
    if t % 5 == 0 and nb > 1:                      # a box touching the previous one
        boxes[1, :2] = boxes[0, :2] + [0.5 * (boxes[0, 3] + boxes[1, 3]) + 0.005, 0]
        boxes[1, 6] = boxes[0, 6] = 0.0
    n = int(rng.choice([500, 5000, 40000]))
    bg = np.c_[rng.uniform(-45, 45, (n, 2)), rng.uniform(-2, 2, n)]
    obj = []
    for b in boxes:                                 # dense points inside and just around each box
        u = rng.uniform(-0.6, 0.6, (300, 3)) * b[3:6]
        c, s = np.cos(b[6]), np.sin(b[6])
        obj.append(np.c_[u[:, 0] * c - u[:, 1] * s + b[0], u[:, 0] * s + u[:, 1] * c + b[1], u[:, 2] + b[2]])
    pts = np.r_[bg, np.concatenate(obj)]
    pts = np.c_[pts, rng.uniform(0, 1, len(pts))].astype(np.float32 if t % 2 else np.float64)
    rng.shuffle(pts)
    if t % 7 == 0:
        pts[rng.integers(0, len(pts), 20), 2] = np.nan
    mask = rng.uniform(size=nb) > 0.1
    sp = [float(rng.choice([0.8, 0.95, 1.0])), float(rng.choice([1.0, 1.05, 1.25]))]
    return boxes, pts, mask, sp


def test_sorted_scaling_equals_full_scan():
    rng = np.random.default_rng(1)
    rescaled = removed = 0
    for t in range(200):
        boxes, pts, mask, sp = _scene(rng, t)
        a_pts, a_box, b_pts, b_box = pts.copy(), boxes.copy(), pts.copy(), boxes.copy()
        np.random.seed(1000 + t)
        ra, rba = au._scale_pre_object_full_scan(a_box, a_pts, mask, sp)
        after_a = np.random.random()
        np.random.seed(1000 + t)
        rb, rbb = au._scale_pre_object_sorted(b_box, b_pts, mask, sp)
        after_b = np.random.random()
        assert ra.dtype == rb.dtype and np.array_equal(ra, rb, equal_nan=True), t
        assert np.array_equal(rba, rbb), t
        assert np.array_equal(a_pts, b_pts, equal_nan=True) and np.array_equal(a_box, b_box), t
        assert (ra is a_pts) == (rb is b_pts), t
        assert after_a == after_b, t
        rescaled += int((~np.isclose(rba[:, 3], boxes[:, 3])).sum())
        removed += len(pts) - len(ra)
    assert rescaled > 1000 and removed > 10000          # the cases exercise scaling and removal


def test_sorted_scaling_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(au, '_scale_pre_object_sorted', lambda *a: calls.append('sorted') or (a[1], a[0]))
    monkeypatch.setattr(au, '_scale_pre_object_full_scan', lambda *a: calls.append('full') or (a[1], a[0]))
    box = np.array([[0, 0, 0, 2, 2, 2, 0.0]])
    big = np.zeros((loader_fast.SORTED_SCALE_MIN_POINTS, 4))
    au.scale_pre_object(box, big[:-1], np.ones(1, bool), [0.9, 1.1])
    au.scale_pre_object(box, big, np.ones(1, bool), [0.9, 1.1])
    monkeypatch.setenv('ST3D_LOADER_FAST', '0')
    au.scale_pre_object(box, big, np.ones(1, bool), [0.9, 1.1])
    assert calls == ['full', 'sorted', 'full']


def test_read_bins_equals_fromfile(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    paths = []
    for i in range(23):
        p = tmp_path / ('%02d.bin' % i)
        rng.normal(size=int(rng.integers(0, 5000)) * 5).astype(np.float32).tofile(p)
        paths.append(p)
    ref = [np.fromfile(str(p), dtype=np.float32, count=-1) for p in paths]
    got = loader_fast.read_bins(paths)
    assert len(got) == len(ref) and all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(ref, got))
    loader_fast._pool_pid = -1                      # as in a forked worker: a new pool is made
    got = loader_fast.read_bins(paths)
    assert all(np.array_equal(a, b) for a, b in zip(ref, got)) and loader_fast._pool_pid == os.getpid()
    monkeypatch.setenv('ST3D_LOADER_FAST', '0')
    assert all(np.array_equal(a, b) for a, b in zip(ref, loader_fast.read_bins(paths)))
    with pytest.raises(FileNotFoundError):
        monkeypatch.setenv('ST3D_LOADER_FAST', '1')
        loader_fast.read_bins(paths + [tmp_path / 'missing.bin'])


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='fork')
def test_read_bins_after_fork(tmp_path):
    p = tmp_path / 'a.bin'
    np.arange(50, dtype=np.float32).tofile(p)
    loader_fast.read_bins([p, p])                  # the parent's pool exists before the fork
    pid = os.fork()
    if pid == 0:
        ok = all(np.array_equal(x, np.arange(50, dtype=np.float32)) for x in loader_fast.read_bins([p, p, p]))
        os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0


def test_nuscenes_get_sweep_raw_equals_file(tmp_path):
    from easydict import EasyDict
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    rng = np.random.default_rng(3)
    pts = rng.normal(scale=20, size=(3000, 5)).astype(np.float32)
    pts[:40, :2] = rng.uniform(-0.9, 0.9, (40, 2))  # ego points that remove_ego_points drops
    pts.tofile(tmp_path / 's.bin')
    ds = object.__new__(NuScenesDataset)
    ds.root_path, ds.training, ds.dataset_cfg = tmp_path, True, EasyDict()
    tm = np.eye(4)
    tm[:3, 3] = [1.0, -2.0, 0.1]
    for info in ({'lidar_path': 's.bin', 'transform_matrix': tm, 'time_lag': 0.05},
                 {'lidar_path': 's.bin', 'transform_matrix': None, 'time_lag': 0.0}):
        a, ta = ds.get_sweep(dict(info))
        b, tb = ds.get_sweep(dict(info), raw=loader_fast.read_bins([tmp_path / 's.bin', tmp_path / 's.bin'])[0])
        assert a.dtype == b.dtype and np.array_equal(a, b) and np.array_equal(ta, tb)
