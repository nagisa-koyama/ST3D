"""Item 133 V (experiments_md T05 §5 item 133): occupied voxels and points per voxel of the lattice swaps' inputs."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item133_voxel_stats as m  # noqa: E402

VS = [0.1, 0.1, 0.15]
PCR = [-75.2, -75.2, -2.0, 75.2, 75.2, 4.0]


def test_radius_bins_last_edge_open():
    xy = np.array([[0.0, 0.0], [9.99, 0.0], [10.0, 0.0], [69.9, 0.0], [70.0, 0.0], [74.0, 74.0], [500.0, 0.0]])
    assert m.radius_bins(xy, m.EDGES10).tolist() == [0, 0, 1, 6, 7, 7, 7]
    b15 = m.radius_bins(np.array([[1.49, 0.0], [1.5, 0.0], [73.6, 0.0], [100.0, 0.0]]), m.EDGES15)
    assert b15.tolist() == [0, 1, 49, 49]


def test_occupancy_counts_points_per_voxel_uncapped():
    pts = np.array([[1.01, 1.01, 0.01], [1.02, 1.03, 0.02], [1.05, 1.08, 0.05],   # one voxel, 3 points (z 0.10 would be the next voxel: 2.10 / 0.15 = 14)
                    [1.11, 1.01, 0.01],                                        # its x neighbour
                    [1.01, 1.01, 0.16]], dtype=np.float32)                     # its z neighbour
    centre, counts = m.occupancy(pts, VS, PCR)
    assert sorted(counts.tolist()) == [1, 1, 3]
    assert len(centre) == 3
    many = np.tile(np.array([[5.05, 5.05, 0.05]], dtype=np.float32), (40, 1))
    assert m.occupancy(many, VS, PCR)[1].tolist() == [40]          # not capped at MAX_POINTS_PER_VOXEL


def test_frame_stats_consistent_and_out_of_grid_dropped():
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.uniform([-70, -70, -1.5], [70, 70, 3.5], (5000, 3)),
                          np.array([[0.0, 0.0, 10.0], [80.0, 0.0, 0.0]])], 0).astype(np.float32)   # two outside the grid
    s = m.frame_stats(pts, VS, PCR)
    assert s['points10'].sum() == s['points15'].sum() == 5000
    assert s['voxels10'].sum() == s['voxels'] == s['ppv_hist'].sum()
    assert (s['ppv_hist'] * np.arange(m.PPV_MAX + 1)).sum() == 5000
    assert m.frame_stats(np.zeros((0, 4), dtype=np.float32), VS, PCR)['voxels'] == 0


def test_hist_quantiles():
    h = np.zeros(20, dtype=np.int64)
    h[1], h[2], h[10] = 80, 10, 10
    assert m.hist_quantiles(h) == [1.0, 1.0, 2.0]          # 90 % of the values are <= 2
    h[2] = 5
    assert m.hist_quantiles(h) == [1.0, 1.0, 10.0]
    assert np.isnan(m.hist_quantiles(np.zeros(5))[0])


def test_match_reading():
    p = np.array([100.0, 100.0, 50.0, 0.5, 0.0])
    l_ = np.array([100.0, 130.0, 40.0, 5.0, 3.0])
    r = m.match_reading(p, l_)
    assert r['bins_read'] == 3                       # the 0.5 and 0 bins hold < 1 % of h^lat's points
    assert abs(r['ratio_min'] - 0.8) < 1e-9 and abs(r['ratio_max'] - 1.3) < 1e-9
    assert abs(r['share_outside'] - 100.0 / 250.5) < 1e-9   # only 1.3 is outside [0.8, 1.25]
