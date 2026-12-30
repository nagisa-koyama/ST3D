"""tools/analysis/item177_sweep_ground.py recovers a known height offset between two scans of a sloped road."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item177_sweep_ground as G  # noqa: E402


def road(seed, dz, n=60000):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-30, 30, (n, 2))
    z = 0.02 * xy[:, 1] - 1.8 + dz + rng.normal(0, 0.01, n)
    return np.c_[xy, z]


def test_known_offset_and_thickness():
    a, b = road(0, 0.0), road(1, 0.12)
    plane = (0.0, 0.02, -1.8)
    ka, za = G.flat_cells(a, plane, G.NEAR)
    kb, zb = G.flat_cells(b, plane, G.NEAR_EARLIER)
    c, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    assert len(c) > 1000
    assert abs(np.median(zb[ib] - za[ia]) - 0.12) < 0.005
    alone = G.around(a, ka, za)
    assert G.spread(alone) < 0.04
    assert abs(np.median(G.around(b, ka, za)) - 0.12) < 0.005
    assert G.spread(np.r_[alone, G.around(b, ka, za)]) > 0.10


def test_a_step_is_not_a_flat_cell():
    a = road(0, 0.0)
    box = a[(np.abs(a[:, 0] - 10) < 1) & (np.abs(a[:, 1] - 10) < 1)].copy()
    box[:, 2] += 0.2                                      # a kerb-high object over the same cells
    k0, _ = G.flat_cells(a, (0.0, 0.02, -1.8), G.NEAR)
    k1, _ = G.flat_cells(np.r_[a, box], (0.0, 0.02, -1.8), G.NEAR)
    assert len(k0) - len(k1) >= 9
