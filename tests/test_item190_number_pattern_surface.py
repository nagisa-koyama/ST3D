"""Item 190: every arm draws the same number of points per group, `on` only on the recorded lines, `any` only on surfaces that the recorded cloud scans."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT))
import _init_path  # noqa: F401,E402
import analysis.item190_number_pattern_surface as M  # noqa: E402
from pcdet.datasets.waymo.waymo_rings import top_columns_and_elevations  # noqa: E402

EXT = np.eye(4); EXT[:3, 3] = [1.4, 0.0, 2.2]
EL = np.radians(np.linspace(2, -17, 64))


def at(az, el, r):
    """Points seen from the sensor at azimuth / elevation / range, in the vehicle frame."""
    az, el, r = np.broadcast_arrays(az, el, r); return np.c_[r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)].reshape(-1, 3) + EXT[:3, 3]


def recorded(rows=range(20, 30), r=30.0):
    """A wall scanned by ten lines."""
    az = np.radians(np.arange(-10, 10, 0.136)); return np.concatenate([at(az, EL[k], r) for k in rows]).astype(np.float32), np.repeat(list(rows), len(az))


def test_phase_is_the_place_between_two_recorded_lines():
    p, row = recorded(); maps = M.line_maps(p, row, EXT); gap = EL[0] - EL[1]
    for want in (0.02, 0.3, 0.5, 0.97):
        q = at(np.radians(np.linspace(-8, 8, 50)), EL[25] + want * gap, 30.0); assert np.allclose(M.phases(q, *maps, EXT), want, atol=0.02)
    nowhere = np.concatenate([at(np.radians([0.0]), EL[25] + 0.5 * gap, 33.0), at(np.radians([0.0]), EL[19] + 0.5 * gap, 30.0), at(np.radians([40.0]), EL[25] + 0.5 * gap, 30.0), at(np.radians([0.0]), EL[30] - 0.5 * gap, 30.0)])
    assert np.isnan(M.phases(nowhere, *maps, EXT)).all()                                     # behind the wall, above and below the scanned part, beside it


def test_lines_come_from_the_recorded_elevation_not_from_the_table():
    p, row = recorded(); el0 = top_columns_and_elevations(p, EXT)[1]; shifted = at(np.arctan2(p[:, 1] - EXT[1, 3], p[:, 0] - EXT[0, 3]), el0 + 0.4 * (EL[0] - EL[1]), 30.0)
    ph = M.phases(shifted, *M.line_maps(shifted, row, EXT), EXT); ok = ~np.isnan(ph); assert ok.mean() > 0.8 and np.minimum(ph[ok], 1 - ph[ok]).max() < 0.02


def test_pools():
    ph = np.array([0.01, 0.2, 0.5, 0.8, 0.99, np.nan]); v = M.pools(ph); assert v['on'].tolist() == [True, False, False, False, True, False] and v['any'].sum() == 5 and v['all'].all()


def test_every_arm_gets_the_same_number_per_group():
    rng = np.random.default_rng(0); ph = np.where(rng.random(6000) < 0.3, np.nan, rng.random(6000)); g = rng.integers(0, 4, 6000); g[g == 3] = 2; mine = np.repeat([0, 1, 2, 3], [100, 900, 50, 40]); rate = np.array([1.0, 1.0, 4.0, 1.0])
    pick, fill = M.draw(ph, g, mine, rate, np.random.default_rng(1)); n = {a: np.bincount(g[i], minlength=4) + np.bincount(mine[fill], minlength=4) for a, i in pick.items()}
    assert set(pick) == {'on', 'any', 'all'} and all(np.array_equal(v, n['on']) for v in n.values()) and n['on'].tolist() == [100, 900, 200, 40]          # group 1 is short of points on lines, group 3 has no candidate: recorded points fill up
    assert np.bincount(mine[fill], minlength=4)[3] == 40 and np.bincount(mine[fill], minlength=4)[1] > 0 and all(len(set(i)) == len(i) for i in pick.values()) and not np.isnan(ph[pick['any']]).any()
    assert ((ph[pick['on']] < 1 / 8) | (ph[pick['on']] > 7 / 8)).all() and np.isnan(ph[pick['all']]).any()


def test_groups_are_objects_first_then_range_bins():
    box = [np.array([20.0, 0, 1, 4, 2, 2, 0.0])]; p = np.array([[20.0, 0.5, 1], [20, 5, 1], [0.2, 0, 1]]); assert M.groups(p, box, [0.0] * 3, 72).tolist() == [0, 1 + int(np.hypot(20, 5) / 1.5), 1]


def test_offsets_hold_the_time_span_of_item_188():
    assert max(M.OFFSETS) == 15 and min(M.OFFSETS) == -15 and len(M.OFFSETS) == 16 and 0 not in M.OFFSETS and M.C == 0.8 and M.ARMS == ('S', 'on', 'any', 'all')
