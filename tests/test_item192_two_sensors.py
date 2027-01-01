"""Item 192: the sensor-independent line maps, phases and face pools equal item 190b's on Waymo's geometry; the frames and the density rate of the two new sensors."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import _init_path  # noqa: F401,E402
import analysis.item192_two_sensors as T  # noqa: E402
import test_item190b_faces as Q  # noqa: E402

M, F, EXT = T.M, T.F, Q.EXT


def waymo_view(p):
    """What item 190b reads from Waymo's extrinsic, in the order of T.view."""
    az, el, r, col = F.view(p, EXT); return col, el, r, az


def cloud(rng, n=4000):
    """Random points around the rear side of the box, on and between its lines, and a wall behind it."""
    y, k, f = rng.uniform(-1.2, 1.2, n), rng.integers(11, 16, n), rng.choice([0.0, 0.05, 0.3, 0.5, 0.9], n); z = np.array([Q.line_height(i) for i in range(11, 17)])
    z = z[k - 11] * (1 - f) + z[k - 10] * f; return np.c_[np.where(rng.random(n) < 0.7, Q.X, 34.0) + rng.normal(0, 0.05, n), y, z]


def test_lines_and_phases_are_item_190s():
    one, row, _ = Q.scene(); p = cloud(np.random.default_rng(0)); v = waymo_view(one); W = M.line_maps(one, row, EXT); maps = T.line_maps(*v[:3], row, width=W[0].shape[1])
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(W, maps)); a, b = M.phases(p, *W, EXT), T.phases(*waymo_view(p)[:3], *maps, chunk=700); assert np.array_equal(a, b, equal_nan=True) and 200 < (~np.isnan(a)).sum() < len(p)


def test_pools_are_item_190bs():
    rng = np.random.default_rng(1); one, row, _ = Q.scene(); p = cloud(rng); W = M.line_maps(one, row, EXT); g, mine = np.where(p[:, 0] < 32, 0, 1), np.zeros(len(one), int); ph = M.phases(p, *W, EXT)
    a, b = F.face_pools(p, one, g, mine, [Q.BOX], W, Q.CAL, ph), T.face_pools(p, one, g, mine, [Q.BOX], W, waymo_view(p), waymo_view(one), np.asarray(Q.CAL['inclinations'], np.float64), ph)
    assert all(np.array_equal(a[k], b[k]) for k in a) and 0 < a['on'].sum() < a['any'].sum() < a['all'].sum()


def test_view():
    o = np.array([0.5, 0.0, 1.86]); col, el, r, az = T.view(np.array([[10.5, 0.001, 1.86], [0.5, 10.0, 11.86], [-9.5, -0.001, 1.86]]), o)
    assert col.tolist() == [0, 450, 900] and np.allclose(el, [0, np.pi / 4, 0], atol=1e-3) and np.allclose(r, [10, np.hypot(10, 10), 10]) and np.allclose(az, [0, np.pi / 2, -np.pi], atol=1e-3)


def test_rate():
    nus = {'n008': np.full(15, 300.0), 'n015': np.full(15, 300.0)}; q = T.rate_from(nus, np.r_[np.full(7, 100.0), np.full(8, 600.0)]); d = (np.arange(72) + 0.5) * 1.5
    assert np.allclose(q[d < 32.5], 3.0) and np.allclose(q[d > 37.5], 0.5) and q.shape == (72,)


class Track:
    """Two keyframes: the vehicle drives 2 m ahead and turns left by 90 degrees; a parked car stays at (10, 0) of the world, 1 m above its ground."""
    def __init__(self):
        turn = np.eye(4); turn[:2, :2] = [[0, -1], [1, 0]]; turn[:3, 3] = [2, 0, 0]; self.frames = [dict(S=np.eye(4), t=0.0), dict(S=np.linalg.inv(turn), t=0.2)]; self.scene_order = {'s': [0, 1]}


def test_lyft_neighbour_frame():
    s = T.Lyft.__new__(T.Lyft); s.track, s.at = Track(), {0: ('s', 0), 1: ('s', 1)}; s.ds = type('D', (), dict(remove_ego_points=staticmethod(lambda p: p)))(); s._raw = lambda j, n: np.array([[10, 0, 1, 7, 0]], np.float32)
    assert s.near(0) == [(0.2, 1)] and np.allclose(s.cloud(0, 1), [[0, -8, 1, 7, 0]], atol=1e-5)                                       # frame 0's point, seen from the turned vehicle: to its right
    assert np.allclose(T.rigid(s.cloud(0, 1), s.to(1, 0)), [[10, 0, 1, 7, 0]], atol=1e-5) and abs(s.moved(0, 1) - 2.0) < 1e-9


def test_rule_a_keeps_what_the_scoring_reads():
    b = np.array([[74.0, 0, 0], [0, 75.5, 0]]); assert T.Panda.keep(None, b).tolist() == [True, False] and T.Lyft.keep(None, b).all()


def test_count_is_per_box():
    """The first version took the kernel's output for a tensor and failed on the first PandaSet frame."""
    box = np.array([[10.0, 0, 1, 4, 2, 2, 0], [20.0, 0, 1, 4, 2, 2, 0]]); p = np.array([[10, 0, 1, 0], [11, 0.5, 1.5, 0], [20, 0, 1, 0], [30, 0, 1, 0]], np.float32); assert T.count(p, box).tolist() == [2, 1] and T.count(p, box[:0]).tolist() == []


def test_official_ap_and_shares():
    """A hundred frames with two cars each; the detector finds the first car of every frame and a false box at a low score: half of the cars at full precision, AP 50 up to
    one recall point (the evaluator needs more cars than recall points)."""
    gt = {i: np.array([[10.0 + i % 50, 0, 1, 4, 2, 1.5, 0], [30.0, 15, 1, 4, 2, 1.5, 1.0]], np.float32) for i in range(100)}; rec = {i: (np.concatenate([b[:1], b[:1] + [0, 40, 0, 0, 0, 0, 0]]).astype(np.float32), np.array([0.9 - 0.001 * i, 0.1], np.float32)) for i, b in gt.items()}
    a, b = T.official((rec, gt)); e = T.shares(rec, gt, 0.7); assert 47.4 < a <= 52.6 and abs(a - b) < 1e-6 and np.allclose(e, np.tile([0.5, 0.0], 100))
