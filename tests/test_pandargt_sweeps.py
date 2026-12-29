"""PandarGT's stored order as sweeps (pcdet/datasets/pandaset/pandargt_sweeps.py) and the missing-return count on it
(tools/analysis/reflection_raydrop_m1.py, sensor `pandargt`; experiments_md 20261003_05 §5 item 172). CPU only."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from easydict import EasyDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pcdet.datasets.pandaset import pandargt_sweeps as G  # noqa: E402

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'analysis', 'reflection_raydrop_m1.py')
spec = importlib.util.spec_from_file_location('reflection_raydrop_m1_for_gt', TOOL)
m1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m1)
STEP = 0.107


def raster(n_sweeps=12):
    """Azimuth, sector and sweep of every firing: three sectors fire together, middle, left, right, back and forth."""
    phase = np.arange(-10.4, 10.4, STEP)
    az, sec, swp = [], [], []
    for k in range(n_sweeps):
        for p in (phase if k % 2 == 0 else phase[::-1] + STEP / 2):
            az += [p, p + 19.9, p - 20.3]; sec += [1, 2, 0]; swp += [k] * 3
    return np.array(az), np.array(sec), np.array(swp)


def misplaced(ids, truth):
    """Share of returns outside the run that holds most of their sweep."""
    return 1.0 - sum(np.unique(ids[truth == t], return_counts=True)[1].max() for t in np.unique(truth)) / len(ids)


def test_sectors_and_sweeps_of_a_full_raster():
    az, sec, swp = raster()
    np.testing.assert_array_equal(G.sectors(az), sec)
    ids = G.sweep_ids(az)
    assert misplaced(ids, sec * 100 + swp) < 0.01 and len(np.unique(ids)) == 36       # a turn may keep one return more


@pytest.mark.parametrize('seed', [0, 1])
def test_random_non_returns_do_not_move_the_borders(seed):
    """The borders overlap (a return at 10 deg is the middle's or the left's): the neighbours decide it."""
    az, sec, swp = raster()
    keep = np.random.default_rng(seed).random(len(az)) > 0.4
    np.testing.assert_array_equal(G.sectors(az[keep]), sec[keep])
    assert misplaced(G.sweep_ids(az[keep]), (sec * 100 + swp)[keep]) < 0.02


def test_a_silent_sector_leaves_the_others_right():
    az, sec, swp = raster()
    keep = ~((sec == 1) & (np.abs(az) < 11))                       # the middle sector sees sky only
    np.testing.assert_array_equal(G.sectors(az[keep]), sec[keep])


def test_the_missing_rate_of_a_wall_is_recovered():
    """Single and double gaps at a known rate on one surface: h = missing slots / (missing slots + eligible returns)."""
    az, sec, _ = raster(40)
    rng = np.random.default_rng(3)
    miss = np.zeros(len(az), bool)
    for s in range(3):
        m = np.flatnonzero(sec == s)
        for i in rng.choice(np.arange(5, len(m) - 5, 8), 300, replace=False):
            miss[m[i]] = True
    a = az[~miss]
    n = len(a)
    sl, _, _ = m1.frame_slots(G.sweep_ids(a), a, np.full(n, 15.0), np.full(n, 1.0), np.ones(n), STEP, 0.25)
    holes = int(sl['count'][sl['hole']].sum())
    assert abs(holes - miss.sum()) <= 0.02 * miss.sum()            # but for the few at a sweep's turn
    assert sl['count'][sl['hole']].max() <= 4


def test_the_loader_takes_each_devices_own_origin(monkeypatch):
    """REFLECTION_DROP classifies ranges and heights about the sensor: before item 172 the loader used Pandar64's origin
    whatever the device."""
    import pandas as pd
    from pcdet.datasets.pandaset import pandaset_dataset as D
    from pcdet.datasets.pandaset.pandaset_rings import ORIGIN
    from pcdet.datasets import reflection_drop as R
    seen = []
    monkeypatch.setattr(R, 'keep_mask', lambda xyz, inten, cfg, key: (seen.append(xyz.copy()) or np.ones(len(xyz), bool), None))
    monkeypatch.setattr(D.pd, 'read_pickle', lambda p: pd.DataFrame(dict(x=[1., 1.], y=[20., 20.], z=[0., 0.], i=[5., 5.],
                                                                        t=[0., 0.], d=[0, 1])))
    monkeypatch.setattr(D.ps.geometry, 'lidar_points_to_ego', lambda xyz, pose: xyz)
    for device, origin in ((0, ORIGIN), (1, G.ORIGIN_GT)):
        ds = D.PandasetDataset.__new__(D.PandasetDataset)
        ds.training, ds.ring_pattern_cfg, ds.ring_fov_cut_cfg = True, None, None
        ds.dataset_cfg = EasyDict(LIDAR_DEVICE=device, TRAIN_FACTOR_SWAP=dict(REFLECTION_DROP=dict(MODE='random')))
        seen.clear()
        ds._get_lidar_points(dict(lidar_path='x', sequence='001', frame_idx=0), None)
        np.testing.assert_allclose(seen[0], np.array([[1., 20., 0.]]) - origin)
