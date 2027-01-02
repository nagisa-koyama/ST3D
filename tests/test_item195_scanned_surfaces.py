"""experiments_md episodes/20270102_01, item 195: KEEP_SCANNED_SURFACES, the accumulated points on surfaces that the present nuScenes frame scans.

- the pieces equal item 190b's / 193's functions, which set the rule on Waymo;
- a made-up scene: between two lines stays, a hidden side, the space above the covered part and the space behind a surface go;
- the configuration is EQ's plus the one key; the loader asks for motion compensation.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
import _init_path  # noqa: F401,E402

from pcdet.datasets.nuscenes import scanned_surfaces as S  # noqa: E402

EQ = 'cfgs/da-ieee-access-analysis/item143/centerpoint-item143-eq-nuscenes2waymo.yaml'
X = 'cfgs/da-ieee-access-analysis/item195/centerpoint-item195-scanned-nuscenes2waymo.yaml'


def _sphere(az, el, r):
    return np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], -1)


def _ring_el(ring):
    return np.radians(-30.67 + np.asarray(ring) * 41.33 / 31)


def test_pieces_equal_the_rule_of_items_190b_and_193():
    import analysis.item193_accumulated_top as I
    rng = np.random.default_rng(0)
    boxes = np.concatenate([rng.uniform(-30, 30, (12, 2)), rng.uniform(-2, 0, (12, 1)), rng.uniform(1, 6, (12, 3)), rng.uniform(-4, 4, (12, 1))], 1)
    p = np.concatenate([b[:3] + rng.normal(0, 2, (400, 3)) for b in boxes] + [rng.uniform(-60, 60, (3000, 3)) * [1, 1, 0.05]])
    assert np.array_equal(S.owner(p, boxes, 0.1), I.claim(p, boxes, 0.1, last=True)) and (S.owner(p, boxes, 0.1) >= 0).sum() > 500
    b = boxes[3]
    q, one = p[S.owner(p, boxes, 0.1) == 3], p[S.owner(p, boxes, 0.1) == 3][::7]
    lq, l1 = I.F.A.in_box(q, b, 0.1)[1], I.F.A.in_box(one, b, 0.1)[1]
    assert np.allclose(S.local(q, b), lq) and np.array_equal(S.face_of(lq, b), I.F.faces(lq, b))
    az, el, r, _ = S.angles(q)
    want = I.F.common(I.F.faces(lq, b), az, lq[:, 2], r, S.LINE_GAP * r, I.F.faces(l1, b), S.angles(one)[0], l1[:, 2])
    got = S.on_covered_part(S.face_of(lq, b), az, lq[:, 2], r, S.face_of(l1, b), S.angles(one)[0], l1[:, 2])
    assert np.array_equal(got, want) and 0 < got.sum() < len(got)
    E = np.sort(rng.uniform(-0.5, 0.2, (S.N_RINGS, 50)), 0)[::-1]
    R = rng.uniform(5, 40, (S.N_RINGS, 50))
    R[rng.random(R.shape) < 0.3] = np.nan
    el, r, col = rng.uniform(-0.6, 0.3, 4000), rng.uniform(3, 45, 4000), rng.integers(0, 50, 4000)
    got = S.between_lines(el, r, col, E, R, 0.3)
    assert np.array_equal(got, I._between(el, r, col, E, R, 0.3, 0.0)) and 0 < got.sum() < 4000


def _wall(rings, dist=20.0, half=3.0):
    """Present points on a wall at x = dist, and their rings."""
    pts, ring = [], []
    for k in rings:
        az = np.radians(np.arange(-np.degrees(np.arctan(half / dist)), np.degrees(np.arctan(half / dist)), 0.332))
        el = np.full(len(az), _ring_el(k))
        pts.append(_sphere(az, el, dist / (np.cos(el) * np.cos(az)))); ring.append(np.full(len(az), k))
    return np.concatenate(pts).astype(np.float32), np.concatenate(ring).astype(np.float32)


def test_background_between_two_lines_stays_and_beyond_them_goes():
    one, ring = _wall([20, 21, 22])
    def at(ring_pos, x):
        el = _ring_el(ring_pos)
        return _sphere(0.01, el, x / (np.cos(el) * np.cos(0.01)))
    acc = np.stack([at(20.5, 20.0), at(21.4, 20.1), at(23.5, 20.0), at(18.5, 20.0), at(20.5, 23.0), at(20.5, 15.0)]).astype(np.float32)
    assert S.scanned(acc, one, ring, np.zeros((0, 7))).tolist() == [True, True, False, False, False, False]


def test_object_keeps_its_scanned_side_and_loses_the_hidden_one():
    box = np.array([22.0, 0.0, 0.0, 4.0, 6.0, 1.6, 0.0])                                   # front face at x = 20, hidden face at x = 24
    one, ring = _wall([22, 23], half=2.8)                                                  # lines at elevation -1.3 and 0 deg: z -0.47 and ~0
    gap = S.LINE_GAP * 20
    acc = np.array([[20.0, 0.5, -0.2], [20.0, 0.5, one[:, 2].max() + 0.8 * gap], [20.0, 0.5, 0.79], [24.0, 0.5, -0.2], [22.0, 2.99, -0.2], [20.0, 3.05, -0.2]], np.float32)
    got = S.scanned(acc, one, ring, box[None])
    assert got.tolist() == [True, True, False, False, False, False]
    assert not S.scanned(acc, one[:0], ring[:0], box[None]).any()                          # no present point on the object: no scanned surface
    assert S.scanned(acc[:0], one, ring, box[None]).shape == (0,)


def test_range_image_puts_the_highest_line_first_and_fills_one_column():
    one, ring = _wall([5, 6], dist=10.0)
    E, R = S.range_image(one, ring)
    rows = np.flatnonzero(~np.isnan(E).all(1))
    assert rows.tolist() == [S.N_RINGS - 7, S.N_RINGS - 6] and np.nanmean(E[rows[0]]) > np.nanmean(E[rows[1]]) and np.nanmin(R) > 9.9


def _load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd(); os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(cwd)


def _plain(x):
    return {k: _plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'} if isinstance(x, dict) else [_plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def test_config_is_eq_plus_the_key():
    a, b = _plain(_load(X)), _plain(_load(EQ))
    for k in ('NUSCENES_N008', 'NUSCENES_N015'):
        assert a['DATA_CONFIGS'][k].pop('KEEP_SCANNED_SURFACES') is True and 'KEEP_SCANNED_SURFACES' not in b['DATA_CONFIGS'][k]
        assert a['DATA_CONFIGS'][k]['GT_BOXES_MOTION_COMPENSATION'] is True
    assert a == b
