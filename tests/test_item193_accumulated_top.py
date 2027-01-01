"""Item 193: the clouds of the factor swap of accumulation (tools/analysis/item193_accumulated_top.py) against the functions they replace. CPU, no data."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO))
import analysis.item193_accumulated_top as I  # noqa: E402
from pcdet.datasets.motion_compensation import move_points_between_boxes  # noqa: E402
from pcdet.datasets.waymo import waymo_factor_swap as wfs  # noqa: E402


def scene(n=40000, seed=0):
    r = np.random.default_rng(seed); b = np.c_[r.uniform(-60, 60, (40, 2)), r.uniform(0.5, 1.5, 40), r.uniform(1, 18, 40), r.uniform(0.6, 3, 40), r.uniform(1, 3, 40), r.uniform(-4, 4, 40)]
    i = r.integers(0, 40, n // 2); near = b[i, :3] + r.uniform(-0.7, 0.7, (n // 2, 3)) * b[i, 3:6]; return np.concatenate([near, np.c_[r.uniform(-130, 130, (n // 2, 2)), r.uniform(-2, 4, n // 2)]]).astype(np.float32), b


def test_groups_and_move_are_the_slow_functions():
    p, b = scene(); assert np.array_equal(I.groups(p, list(b), 80), I.M.groups(p, list(b), [0, 0, 0], 80)); assert (I.groups(p, list(b), 80) < 40).sum() > 1000
    now = {k: b[k] + [2.0, -1.0, 0.1, 0, 0, 0, 0.3] for k in range(40) if k % 5}; then = {k: b[k] for k in range(40)}
    assert np.abs(I.move(p, then, now) - move_points_between_boxes(p, then, now)).max() < 1e-5; assert I.move(p, then, {}) is p and len(I.move(p[:0], then, now)) == 0
    assert np.array_equal(I.groups(p, [], 80), I.M.groups(p, [], [0, 0, 0], 80))


def test_between_is_item_190s_phase():
    r = np.random.default_rng(1); E = np.sort(r.uniform(-0.3, 0.05, (64, 500)), 0)[::-1]; R = 20 + r.uniform(-0.3, 0.3, (64, 500)); E[r.random((64, 500)) < 0.1] = np.nan; R[np.isnan(E)] = np.nan
    col, el, rng = r.integers(0, 500, 20000), r.uniform(-0.35, 0.1, 20000), 20 + r.uniform(-1, 1, 20000); hi, lo, a, b = E[:-1, col], E[1:, col], R[:-1, col], R[1:, col]
    with np.errstate(invalid='ignore'):
        want = ((lo <= el) & (el < hi) & (hi - lo > I.M.MIN_GAP) & (rng >= np.fmin(a, b) - I.M.TOL) & (rng <= np.fmax(a, b) + I.M.TOL)).any(0)
    assert np.array_equal(I._between(el, rng, col, E, R, I.M.TOL, I.M.MIN_GAP), want) and 0.05 < want.mean() < 0.95


def test_build_keeps_the_number_per_object_and_bin_and_the_surfaces():
    p, b = scene(4000, 2); acc, _ = scene(40000, 3); m = I.Maker.__new__(I.Maker); m.n_bins = 80; mine, g = I.groups(p, list(b), 80), I.groups(acc, list(b), 80); ok = acc[:, 0] > 0
    m.split = lambda info: (p, acc, mine, g, ok, list(b), 3.0); one, (broken, surfaces) = m.build({'frame_id': 'seg_004'}); n = np.bincount(mine, minlength=120)
    for x in (broken, surfaces):
        assert np.array_equal(np.bincount(I.groups(x, list(b), 80), minlength=120), n)
    rec = {tuple(v) for v in p}; from_acc = np.array([v for v in broken if tuple(v) not in rec]); assert len(from_acc) and (from_acc[:, 0] > 0).all(); assert any(tuple(v) not in rec and v[0] < 0 for v in surfaces)
    again = m.build({'frame_id': 'seg_004'})[1]; assert np.array_equal(again[0], broken) and np.array_equal(again[1], surfaces)         # one draw per frame


def test_time_of_the_papers_rows_and_the_file_format():
    n = np.array([I.past_clouds('segment-%d_%03d' % (i, i % 7)) for i in range(4000)]); assert set(n) == {8, 10} and abs((n == 10).mean() - 15695 / 28130) < 0.03
    assert I.ARMS == wfs.ACCUMULATED_TOP_ARMS and I.STEP == wfs.ACCUMULATED_TOP_STEP
    x = np.array([[75.3, -80.2, 1.2345]], np.float32); assert np.abs(I.encode([x, x]) * np.float32(I.STEP) - x).max() <= 0.0021
