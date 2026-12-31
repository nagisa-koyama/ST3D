"""Item 186: a car that drives on is one car in G and a trail in E; both keep the recorded cloud's count per range bin; S is the recorded cloud."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT))
import _init_path  # noqa: F401,E402
from analysis.item186_teacher_input_bound import OFFSETS, Clouds, count_voxels, density_ratio, frame_indices, same_detections, thin_to_rate  # noqa: E402
from pcdet.datasets.motion_compensation import boxes_to_frame  # noqa: E402


class Fake:
    """31 frames of a sensor that drives 0.3 m a frame along x behind a car that drives 1 m a frame; one wall point cloud that stands."""
    dataset_cfg = SimpleNamespace(SHIFT_COOR=[0, 0, 0], POINT_CLOUD_RANGE=[-75.2, -75.2, -2, 75.2, 75.2, 4])

    def __init__(self):
        rng = np.random.default_rng(0); self.body = rng.uniform([-2, -0.9, -0.7], [2, 0.9, 0.7], (200, 3)); self.wall = rng.uniform([0, 8, 0], [40, 9, 2], (2000, 3)); self._sweep_infos = []
        for k in range(31):
            pose = np.eye(4); pose[0, 3] = 0.3 * k; box = np.array([[20 + k - 0.3 * k, 0, 1, 4.2, 2, 1.6, 0]])
            self._sweep_infos.append(dict(pose=pose, point_cloud=dict(lidar_sequence='s', sample_idx=k), annos=dict(gt_boxes_lidar=box, name=np.array(['Vehicle']), obj_ids=['a'])))
        self._frame_index = {('s', k): k for k in range(31)}

    def get_lidar(self, seq, k, n=None):
        p = np.concatenate([self.body + [20 + 0.7 * k, 0, 1], self.wall - [0.3 * k, 0, 0]]); return np.concatenate([p, np.zeros((len(p), 1))], 1).astype(np.float32)

    def _tracked_boxes(self, info, S):
        a = info['annos']; return boxes_to_frame(a['gt_boxes_lidar'], a['name'], a['obj_ids'], np.linalg.inv(info['pose']), S)


def test_moving_car():
    ds = Fake(); c = Clouds(ds, [0], np.where(np.arange(72) < 15, 2.0, 0.5)); info = ds._sweep_infos[15]; assert len(c.used(info)) == len(OFFSETS) and c.used(info)[0] is info; v = c.build(info)
    assert np.array_equal(v['S'], ds.get_lidar('s', 15)); road = lambda p: p[np.abs(p[:, 1]) < 2]  # noqa: E731
    centre = 20 + 0.7 * 15; assert np.abs(road(v['G'])[:, 0] - centre).max() <= 2.01 and np.abs(road(v['E'])[:, 0] - centre).max() > 10
    h = lambda p: np.bincount(np.floor(np.hypot(p[:, 0], p[:, 1]) / 1.5).astype(int), minlength=60)  # noqa: E731
    n = h(v['S']); assert np.array_equal(h(v['E'])[:15], 2 * n[:15]) and np.array_equal(h(v['G'])[15:], np.round(n[15:] / 2)) and np.array_equal(h(v['F'])[15:], n[15:])
    again = c.build(info); assert all(np.array_equal(v[k], again[k]) for k in v)
    assert len(c.used(ds._sweep_infos[0])) == 4 and c.used(ds._sweep_infos[0])[0] is ds._sweep_infos[0]


def test_rate_one_on_the_single_cloud_changes_nothing_and_scarce_bins_keep_all():
    ds = Fake(); p = ds.get_lidar('s', 0); pcr = ds.dataset_cfg.POINT_CLOUD_RANGE; rng = np.random.default_rng(1)
    assert np.array_equal(thin_to_rate(p, p, np.ones(72), [0, 0, 0], pcr, rng), p) and np.array_equal(thin_to_rate(p, p, np.full(72, 9.0), [0, 0, 0], pcr, rng), p)


def test_density_ratio(tmp_path):
    import pickle
    h = np.arange(1, 16) * 1.0; pickle.dump({'n008': [({'waymo': {22: {'V1a': 4 * h}}}, {})], 'n015': [({'waymo': {17: {'V1a': 2 * h}}}, {})]}, open(tmp_path / 'nuscenes.pkl', 'wb'))
    pickle.dump({'waymo': [{'V1a': h}]}, open(tmp_path / 'targets.pkl', 'wb')); q = density_ratio((0.5, 0.5), str(tmp_path) + '/'); assert np.allclose(q, 3.0) and len(q) == 72


def test_stored_detections_are_compared():
    import pytest
    a = {'f': (None, np.array([0.9, 0.4, 0.05]))}; assert same_detections(a, {'f': (None, np.array([0.4002, 0.9]))}) < 0.001
    for other in ([0.9, 0.3], [0.9], [0.9, 0.4, 0.3]):
        with pytest.raises(AssertionError):
            same_detections(a, {'f': (None, np.array(other))})


def test_frame_indices_of_a_batch_on_the_gpu():
    """Job 45490 died here: numpy cannot read a CUDA tensor."""
    import torch

    class OnGPU:
        def __init__(self, x): self.x = x
        def detach(self): return self
        def cpu(self): return self.x
        def __array__(self, *a, **k): raise TypeError("can't convert cuda:0 device type tensor to numpy")
    assert frame_indices(OnGPU(torch.tensor([7196.0, 7200.0]))) == [7196, 7200] and frame_indices(np.array([3])) == [3]


def test_voxel_count():
    import torch
    p = np.random.default_rng(0).uniform([-75.2, -75.2, -2], [75.2, 75.2, 4], (50000, 3)).astype(np.float32); p = np.concatenate([p, p[:1000]]); low, size = np.array([-75.2, -75.2, -2], np.float32), np.array([0.1, 0.1, 0.15], np.float32)
    assert count_voxels(torch.tensor(p), torch.tensor(low), torch.tensor(size)) == len(np.unique(np.floor((p - low) / size), axis=0))
