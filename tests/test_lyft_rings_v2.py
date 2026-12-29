"""CPU tests for pcdet/datasets/lyft/lyft_rings_v2.py (experiments_md T05 §5, the Lyft-64 lattice term): the Lyft-64
ring recovery v2 against the two failures v1 showed on the 64-beam clouds (20261010_07 §4).

Each scenario is a synthetic laser-major scan built the way Lyft stores LIDAR_TOP: laser k (top first) sweeps once,
the cloud is motion-compensated to the end of the 0.1 s rotation, and the infos carry the previous sweep's transform
(0.2 s earlier); the raw tables give the next sweep's (0.2 s later). The scenario tests run on BOTH recoveries: v1
(lyft_rings, as its gate ran it on 64-beam: two de-skew passes, the platform start azimuth) is expected to fail them
(strict xfail), v2 to pass."""
import numpy as np
import pytest

from pcdet.datasets.lyft import lyft_rings as lr
from pcdet.datasets.lyft import lyft_rings_v2 as lr2

PERIOD, REF, A0, SIGN = 0.1, 1.0, -1.6499929524499515, -1.0


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def scan(n_lasers=24, spacing=0.17, el_top=2.0, offsets=None, junk=0, v=(12.0, 0.3, 0.0), w=(0.0, 0.0, 0.05),
         wiggle=(0.0, 0.0), sky=None, empty=(), step=0.2, seed=0):
    """(stored xyz, true ring per point, frame dict for lr2.motion_from, v1 info).

    True ego motion: position v tau, attitude w tau + wiggle * tau (tau + 0.2)(tau - 0.2) about x / y (rad/s^3), a
    term zero at the three pose times (-0.2, 0, +0.2 s) that no pose sees but that tilts the cones inside the rotation.
    `offsets` = per-laser horizontal offset (deg); `junk` = points at 1.1 m and a fixed azimuth inserted in the middle
    of every 3rd laser (as Lyft's returns off the vehicle); `sky` = {laser: (from_deg, to_deg)} keeps only that window
    of phase for the laser; `empty` = lasers with no return."""
    rng = np.random.default_rng(seed)
    offsets = np.zeros(n_lasers) if offsets is None else np.asarray(offsets)
    w, v, wig = np.asarray(w, float), np.asarray(v, float), np.asarray([wiggle[0], wiggle[1], 0.0])

    def theta(t):
        return w * t + wig * t * (t + 0.2) * (t - 0.2)

    def pos(t):
        return v * t

    pts, ring = [], []
    s = np.arange(0.0, 1.0, step / 360.0)
    for k in range(n_lasers):
        if k in empty:
            continue
        ph = s[rng.random(len(s)) > 0.05]
        if sky and k in sky:
            lo, hi = sky[k]
            ph = ph[(ph * 360 >= lo) & (ph * 360 <= hi)]
        tau = (ph - REF) * PERIOD
        az = np.radians(A0 + offsets[k] + SIGN * ph * 360.0)
        el = np.radians(el_top - k * spacing)
        r = rng.uniform(8.0, 80.0, len(ph))
        y = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
        th = np.stack([theta(t) for t in tau])
        x = y + np.cross(th, y) + np.stack([pos(t) for t in tau])
        lab = np.full(len(x), k)
        if junk and k % 3 == 1:
            at = len(x) // 16
            jz = np.tile([[1.1 * np.cos(np.radians(-0.2)), 1.1 * np.sin(np.radians(-0.2)), 0.05]], (junk, 1))
            x = np.concatenate([x[:at], jz, x[at:]])
            lab = np.concatenate([lab[:at], np.full(junk, k), lab[at:]])
        pts.append(x)
        ring.append(lab)
    xyz = np.concatenate(pts)
    ring = np.concatenate(ring)

    def T_at(t):
        T = np.eye(4)
        T[:3, :3] = np.eye(3) + skew(theta(t))
        T[:3, 3] = pos(t)
        return T

    fr = {'sweeps': [{'transform_matrix': T_at(-0.2), 'time_lag': 0.2}], 'next_raw': (T_at(0.2), -0.2)}
    return xyz, ring, fr, {'sweeps': fr['sweeps']}


def v1_recover(xyz, info):
    """v1 exactly as its gate ran the 64-beam platform (lyft_deskew_rings.frame_rings, 'platform', no unwrap)."""
    q = lr.deskew_frame(xyz, lr.ego_motion(info), SIGN, A0, PERIOD, REF, iters=2)
    ring, lev = lr.rings_from_deskewed(q, SIGN, A0)
    return q, ring, lev


def v2_recover(xyz, fr):
    res = lr2.recover(xyz, lr2.motion_from(fr), PERIOD, REF)
    return res.q, res.ring, res.lev


def purity(q, ring, lev, rmin=20.0):
    """G2's metric (lyft_deskew_rings.purity)."""
    r = np.hypot(q[:, 0], q[:, 1])
    m = r >= rmin
    el = lr.elevation_deg(q[m])
    return float(np.mean(np.argmin(np.abs(el[:, None] - lev[None, :]), axis=1) == ring[m]))


def run(method, xyz, fr, info):
    return v1_recover(xyz, info) if method == 'v1' else v2_recover(xyz, fr)


METHODS = [pytest.param('v1', marks=pytest.mark.xfail(strict=True, reason='v1 defect on 64-beam (20261010_07 §4)')),
           'v2']
WIGGLE = (-1.2, 1.8)      # rad/s^3: about 0.1 / 0.2 deg of roll / pitch inside the rotation, none at the poses
OFFSETS = np.random.default_rng(7).uniform(-2.5, 2.5, 24)
OFFSETS[0] = 0.8          # the top laser starts just before the platform azimuth (a fragment of a few points in v1)


@pytest.mark.parametrize('method', METHODS)
def test_seam_laser_offsets_and_vehicle_returns(method):
    """Failure 1: per-laser horizontal offsets and near returns at a fixed azimuth split lasers in v1."""
    xyz, ring, fr, info = scan(offsets=OFFSETS, junk=3)
    q, got, lev = run(method, xyz, fr, info)
    assert len(lev) == 24
    assert np.mean(got == ring) > 0.999
    assert np.all(np.diff(lev) < 0)


@pytest.mark.parametrize('method', METHODS)
def test_attitude_change_inside_the_rotation(method):
    """Failure 2: a pitch / roll change inside the rotation that the poses (0.2 s apart) do not see tilts every cone by
    ~0.2 deg; on 0.17 deg lines v1 then puts far points nearest a neighbouring line."""
    xyz, ring, fr, info = scan(wiggle=WIGGLE)
    q, got, lev = run(method, xyz, fr, info)
    assert len(lev) == 24 and np.mean(got == ring) > 0.999
    assert purity(q, got, lev) >= 0.99


def test_the_attitude_scenario_really_tilts_the_cones():
    """Guard on the scenario above: without any attitude correction the far points' elevation error exceeds half a
    line spacing (0.085 deg), and the poses see none of it."""
    xyz, ring, fr, info = scan(wiggle=WIGGLE)
    res = lr2.recover(xyz, lr2.motion_from(fr), PERIOD, REF, attitude=False)
    tilt = np.abs(lr.elevation_deg(res.q) - (2.0 - ring * 0.17))
    assert np.percentile(tilt[np.hypot(res.q[:, 0], res.q[:, 1]) >= 20], 95) > 0.085
    m = lr2.motion_from(fr)
    for t, T in ((-0.2, fr['sweeps'][0]['transform_matrix']), (0.2, fr['next_raw'][0])):
        np.testing.assert_allclose(m['a'] * t + m['b'] * t * t, lr2._rotvec(np.asarray(T)[:3, :3]), atol=1e-12)


def test_both_failures_together_and_the_fit_is_recorded():
    xyz, ring, fr, info = scan(offsets=OFFSETS, junk=3, wiggle=WIGGLE, seed=3)
    res = lr2.recover(xyz, lr2.motion_from(fr), PERIOD, REF)
    assert len(res.lev) == 24 and np.mean(res.ring == ring) > 0.999
    assert purity(res.q, res.ring, res.lev) >= 0.99
    assert res.info['monotone'] and 'A_deg_s' in res.info


def test_v2_matches_v1_where_v1_was_right():
    """No offsets, no near returns, no hidden attitude change: v2 recovers the rings as well as v1 (each may put the
    one point at a seam into the neighbouring laser), and with the previous sweep only its de-skew equals v1's."""
    xyz, ring, fr, info = scan(w=(0.02, -0.03, 0.05))
    q1, r1, l1 = v1_recover(xyz, info)
    res = lr2.recover(xyz, lr2.motion_from(fr, centred=False), PERIOD, REF, attitude=False)
    assert len(l1) == len(res.lev) == 24
    assert np.mean(r1 == ring) > 0.999 and np.mean(res.ring == ring) > 0.999
    # v2 unwraps each laser's firing phase (v1's gate run on 64-beam did not), which moves only the seam points, and
    # takes the firing phase from one more de-skew pass (sub-millimetre)
    same = np.all(np.abs(res.q - q1) < 1e-3, axis=1)
    assert np.mean(same) > 0.999
    v, w = lr.ego_motion(info)
    m = lr2.motion_from(fr, centred=False)
    np.testing.assert_allclose(m['a'], w, atol=1e-12)
    np.testing.assert_allclose(m['c'], v, atol=1e-12)


def test_top_laser_mostly_sky():
    """Sentinel: a laser that returns over 25 deg of its turn only (the top laser in the open) keeps its own ring."""
    xyz, ring, fr, info = scan(offsets=OFFSETS, sky={0: (200.0, 225.0), 1: (10.0, 70.0)}, seed=5)
    assert np.sum(ring == 0) < 150
    res = lr2.recover(xyz, lr2.motion_from(fr), PERIOD, REF)
    assert len(res.lev) == 24 and np.mean(res.ring == ring) > 0.999


def test_a_laser_with_no_return_gives_one_ring_fewer():
    """A laser with no return at all cannot be recovered: the count is 23 and the other lasers keep their rings."""
    xyz, ring, fr, info = scan(empty=(5,), seed=6)
    res = lr2.recover(xyz, lr2.motion_from(fr), PERIOD, REF)
    assert len(res.lev) == 23
    true_rank = np.unique(ring, return_inverse=True)[1]
    assert np.mean(res.ring == true_rank) > 0.999


@pytest.mark.parametrize('fr', [{'sweeps': [], 'next_raw': None},
                                {'sweeps': [{'transform_matrix': None, 'time_lag': 0.0}]},
                                {'sweeps': None}])
def test_no_neighbour_pose_means_no_deskew(fr):
    assert lr2.motion_from(fr) is None
    xyz, ring, _, _ = scan(v=(0, 0, 0), w=(0, 0, 0))
    res = lr2.recover(xyz, None, PERIOD, REF)
    assert len(res.lev) == 24 and np.mean(res.ring == ring) > 0.999


def test_next_sweep_alone_or_previous_alone():
    xyz, ring, fr, info = scan(w=(0.01, -0.02, 0.05))
    prev_only = lr2.motion_from({'sweeps': fr['sweeps'], 'next_raw': None})
    next_only = lr2.motion_from({'sweeps': [], 'next_raw': fr['next_raw']})
    for m in (prev_only, next_only):
        np.testing.assert_allclose(m['a'], [0.01, -0.02, 0.05], atol=1e-9)
        np.testing.assert_allclose(m['c'], [12.0, 0.3, 0.0], atol=1e-9)
        assert np.all(m['b'] == 0) and np.all(m['d'] == 0)


@pytest.mark.parametrize('n', [0, 1, 5, 40])
def test_tiny_clouds(n):
    xyz = np.random.default_rng(0).normal(size=(n, 3)) * 10
    res = lr2.recover(xyz, {'a': np.zeros(3), 'b': np.zeros(3), 'c': np.zeros(3), 'd': np.zeros(3)}, PERIOD, REF)
    assert len(res.ring) == n and res.q.shape == (n, 3)
    keep, kept = lr.ring_pattern_mask(xyz, res.ring, res.lev, 1.33, 0.332, 0.3, 0.7)
    assert keep.shape == (n,)


def test_far_points_too_few_for_the_fit_leave_the_deskew_unchanged():
    """Every point nearer than fit_rmin: no fit, and the result equals the run without the attitude step."""
    xyz, ring, fr, info = scan(seed=9)
    near = xyz * (6.0 / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-9))
    a = lr2.recover(near, lr2.motion_from(fr), PERIOD, REF)
    b = lr2.recover(near, lr2.motion_from(fr), PERIOD, REF, attitude=False)
    assert a.info.get('fit') == 'too few far points'
    assert np.array_equal(a.ring, b.ring) and np.allclose(a.q, b.q)


def test_unwrap_contiguous_equals_v1_unwrap():
    rng = np.random.default_rng(1)
    ring = np.repeat(np.arange(6), 300)
    phase = np.tile(np.linspace(0.0, 0.999, 300), 6)
    phase[::300] = 0.998                     # a first point read as the end of the turn
    phase[299::300] = 0.001                  # a last point read as the start
    phase += rng.normal(0, 1e-4, len(phase))
    phase %= 1.0
    np.testing.assert_array_equal(lr2.unwrap_phase_contiguous(phase, lr2.ring_bounds(ring)),
                                  lr.unwrap_phase_by_ring(phase, ring))
