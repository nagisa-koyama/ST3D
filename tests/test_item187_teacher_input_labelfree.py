"""Item 187: association, movement and the see-through test on made-up scenes; no label is read to build an input."""
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT))
import _init_path  # noqa: F401,E402
import analysis.item187_teacher_input_labelfree as M  # noqa: E402

CAR = lambda x, y=0.0, yaw=0.0: [x, y, 1.0, 4.2, 2.0, 1.6, yaw]  # noqa: E731


def scene():
    """A car driving 7 m per step, one that stands, one seen only in the other clouds and standing there, one ghost."""
    now = (np.array([CAR(20), CAR(30, 6)]), np.zeros(2, int)); others = {}
    for k in (-3, -2, -1, 1, 2, 3):
        b = [CAR(20 + 7 * k, 0, np.pi if k == 2 else 0), CAR(30.2, 6), CAR(50, -8)] + ([CAR(5, 9)] if k == 1 else []); others[k] = (np.array(b), np.zeros(len(b), int))
    return now, others


def test_partners():
    now, others = scene(); who = M.partners(now, others); assert all(list(who[k][:3]) == [0, 1, -1] for k in others) and who[1][3] == -1
    rest = [others[k] for k in others if k != 1] + [now]; assert M.stands(others[1][0][2], 0, rest) and not M.stands(others[1][0][3], 0, rest)
    line, moving = M.tracks(now, others, who); assert list(moving) == [True, False] and abs(line[0][2][6]) < 1e-9                    # k = 2 has a flipped heading
    assert all(len(v) == 0 for v in M.partners((np.zeros((0, 7)), np.zeros(0, int)), {1: (np.zeros((0, 7)), np.zeros(0, int))}).values())


def act(o, p, now, others):
    who = M.partners(now, others); line, moving = M.tracks(now, others, who); b, idx = M.boxes_at(o, line, moving, others, who, now); return M.handle(np.asarray(p, np.float32), b, idx, now[0])


def test_points_follow_their_object():
    """Whatever the cloud's time, the moving car's points land on its present box and nothing else moves; at a detection's own time and in between."""
    now, others = scene(); body = np.array([[-2.0, 0.5, 0.3], [1.0, -0.9, 0.5]])
    for o in (10, -5, -3, -1, 7, -15):
        p = np.concatenate([body + [20 + 1.4 * o, 0, 1], body + [30, 6, 1], body + [50, -8, 1], [[0, 0, 0]]]); out, moved, drop = act(o, p, now, others)
        assert list(moved) == [True, True] + [False] * 5 and not drop.any() and np.allclose(out[:2], body + [20, 0, 1], atol=1e-4) and np.array_equal(out[2:], p[2:].astype(np.float32)), o
    ghost = body + [5, 9, 1]; assert act(5, ghost, now, others)[2].all() and act(4, ghost, now, others)[2].all() and not act(-5, ghost, now, others)[2].any()


def test_past_only():
    """Timing P: partners at -5 and -10 only. A track that ends goes on at its velocity; a car known only now stays where it is."""
    now, others = scene(); past = {k: others[k] for k in (-1, -2)}; body = np.array([[0.5, 0.2, 0.4]])
    out, moved, _ = act(-8, body + [20 - 11.2, 0, 1], now, past); assert moved.all() and np.allclose(out, body + [20, 0, 1], atol=1e-4)
    one = {-1: past[-1], -2: (np.zeros((0, 7)), np.zeros(0, int))}; out, moved, _ = act(-10, body + [6, 0, 1], now, one); assert moved.all() and np.allclose(out, body + [20, 0, 1], atol=1e-4)
    none = {-1: (np.zeros((0, 7)), np.zeros(0, int))}; assert not act(-3, body + [20, 0, 1], now, none)[1].any()


def test_a_turning_car():
    now = (np.array([CAR(20, 0, 0.3)]), np.zeros(1, int)); others = {-1: (np.array([CAR(14, -1, 0.1)]), np.zeros(1, int))}; c, s = np.cos(0.1), np.sin(0.1); x = np.array([2.0, 0.8]); q = [14 + x[0] * c - x[1] * s, -1 + x[0] * s + x[1] * c, 1.2]
    out, moved, _ = act(-5, [q], now, others); c, s = np.cos(0.3), np.sin(0.3); assert moved.all() and np.allclose(out[0], [20 + x[0] * c - x[1] * s, x[0] * s + x[1] * c, 1.2], atol=1e-4)


def test_rates():
    q = np.array([5.0, 1.2, 0.5]); assert np.allclose(M.rate(q, 0.8, 0), [4.0, 0.96, 0.4]) and np.allclose(M.rate(q, 0.8, 1), [4.0, 1.0, 1.0])


def test_voxel_count_is_that_of_the_input():
    rng = np.random.default_rng(0); draw = lambda n: np.c_[rng.uniform(-60, 60, (n, 2)), rng.uniform(-1.5, 3, n), np.zeros(n)].astype(np.float32); one, acc = draw(4000), [draw(4000) for _ in range(4)]  # noqa: E731
    shift, pcr = [0.0, 0.0, -0.044], [-75.2, -75.2, -2, 75.2, 75.2, 4]; q = np.linspace(4, 0.5, 72); rates = [M.rate(q, c, f) for f in (0, 1) for c in (1.0, 0.6)]
    for r, n in zip(rates, M.occupied(one, acc, rates, shift, pcr, 7)):
        p = M.thin(one, acc, r, shift, pcr, 7)[:, :3] + np.array(shift, np.float32); assert n == len(np.unique(np.floor((p - np.array(pcr[:3], np.float32)) / np.array([0.1, 0.1, 0.15], np.float32)).astype(int), axis=0))


def test_seen_through():
    o = np.array([0.0, 0.0, 2.0]); az = np.radians(np.arange(-20, 20, 0.1)); el = np.radians(np.arange(-10, 5, 0.25)); a, e = [x.ravel() for x in np.meshgrid(az, el)]
    d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1); wall = o + 40 * d; probe = o + np.array([[20.0], [39.8], [45.0]]) * d[len(d) // 2]
    assert list(M.seen_through(probe, wall, o)) == [True, False, False]                          # passed through now; the wall itself; behind the wall
    assert not M.seen_through(np.array([[-20.0, 0, 2.0]]), wall, o).any()                        # no return in that direction: unknown
    near = o + 20 * d[np.abs(a) < np.radians(1)]; assert not M.seen_through(o + 19.9 * d[np.abs(a) < np.radians(1)], np.concatenate([wall, near]), o).any()      # a standing object keeps its points


def test_sensor_origins():
    import pytest
    if not Path(M.CALIB).exists():
        pytest.skip('no calibration file here')
    o = np.array(list(M.top_origins().values())); assert len(o) > 200 and o.shape[1] == 3 and (np.abs(o[:, 2] - 2.1) < 0.3).all() and (np.abs(o[:, 1]) < 0.2).all()


def test_inputs_read_no_label():
    src = ''.join(inspect.getsource(f) for f in (M.partners, M.stands, M.tracks, M.boxes_at, M.handle, M.seen_through, M.Clouds.parts, M.neighbours, M.cloud, M._voxels, M.thin)); assert 'annos' not in src and '_tracked_boxes' not in src and 'gt_' not in src


def test_conditions_of_the_paper():
    """Timing P spans the time of the teacher's own accumulation: 22 and 17 sweeps at 20 Hz against frames of 0.1 s; same cuts, cap and network input."""
    import os
    from analysis.item179_activations import load_cfg
    here = os.getcwd(); os.chdir(ROOT / 'tools')
    try:
        c = [load_cfg('cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-%snuscenes2waymo.yaml' % x) for x in ('', 's667-')]
    finally:
        os.chdir(here)
    n = [c[0].DATA_CONFIGS[k].MAX_SWEEPS for k in ('NUSCENES_N008', 'NUSCENES_N015')]; assert n == list(M.B.FRAMES.values()) == [22, 17] and min(M.TIMES['P']) == -10 and (n[1] - 1) * 0.05 <= 1.0 <= (n[0] - 1) * 0.05 and max(M.TIMES['P']) < 0
    assert [tuple(x.SELF_TRAIN.SCORE_THRESH) for x in c] == [M.CUT[666], M.CUT[667]] and tuple(c[0].CLASS_NAMES) == M.NAMES
    assert [p for p in c[0].DATA_CONFIG_TAR.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels'][0].MAX_NUMBER_OF_VOXELS.train == M.B.CAP and list(c[0].DATA_CONFIG_TAR.SHIFT_COOR) == [0.0, 0.0, -0.044]
