"""Item 190b: the face of a labelled box decides what the recorded cloud covers; the edge above its highest line belongs to it, another face does not."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import _init_path  # noqa: F401,E402
import analysis.item190b_faces as F  # noqa: E402
from test_item190_number_pattern_surface import EL, EXT  # noqa: E402

M, CAL = F.M, dict(extrinsic=EXT, inclinations=EL)
BOX = np.array([30.0, 0.0, 1.0, 4.0, 2.0, 1.6, 0.0]); X = 28.0                      # its rear side, 26.6 m ahead of the sensor


def rear(y, z):
    y, z = np.meshgrid(y, z); return np.c_[np.full(y.size, X), y.ravel(), z.ravel()]


def line_height(k):
    return EXT[2, 3] + (X - EXT[0, 3]) * np.tan(EL[k])


def scene():
    """The recorded cloud: lines 12 to 14 on the left half of the rear side."""
    rows = [12, 13, 14]; y = np.arange(-0.9, 0.0, 0.05); one = np.concatenate([rear(y, [line_height(k)]) for k in rows]); return one, np.repeat(rows, len(y)), y


def pools(acc):
    one, row, _ = scene(); maps = M.line_maps(one, row, EXT); g, mine = np.zeros(len(acc), int), np.zeros(len(one), int); return F.face_pools(acc, one, g, mine, [BOX], maps, CAL, M.phases(acc, *maps, EXT))


def test_gaps():
    assert np.allclose(F.line_gaps([0.0, -0.1, -0.3, -0.35]), [0.1, 0.15, 0.125, 0.05])


def test_faces():
    assert F.faces(np.array([[1.9, 0, 0], [-1.9, 0, 0], [0, 0.95, 0], [0, -0.95, 0], [0, 0, 0.79]]), BOX).tolist() == [0, 1, 2, 3, 4]


def test_common_part_of_a_face():
    gap = line_height(12) - line_height(13); top = line_height(12); q = np.array([[X, -0.5, line_height(13) + gap / 2], [X, -0.5, top + 0.5 * gap], [X, -0.5, top + 1.6 * gap], [X, 0.7, line_height(13)], [30.0, -1.0, line_height(13)], [X, -0.5, line_height(13)]])
    v = pools(q); assert v['any'].tolist() == [True, True, False, False, False, True] and v['on'].tolist() == [False] * 5 + [True] and v['all'].all()       # between lines, just above the highest, two lines above, the unseen half, another side, on a line
    assert np.isnan(M.phases(q[1:2], *M.line_maps(*scene()[:2], EXT), EXT)).all()                                                                             # item 190 called the second one another surface


def test_an_object_without_recorded_points_has_no_common_surface_and_the_background_is_item_190s():
    one, row, _ = scene(); maps = M.line_maps(one, row, EXT); acc = rear([-0.5], [line_height(13), line_height(13) + 0.05]); ph = M.phases(acc, *maps, EXT)
    v = F.face_pools(acc, one, np.zeros(2, int), np.ones(len(one), int), [BOX], maps, CAL, ph); assert not v['any'].any() and not v['on'].any()
    v, w = F.face_pools(acc, one, np.ones(2, int), np.ones(len(one), int), [BOX], maps, CAL, ph), M.pools(ph); assert all(np.array_equal(v[a], w[a]) for a in w)


def test_same_number_per_group():
    rng = np.random.default_rng(0); pool = {'on': rng.random(500) < 0.2, 'all': np.ones(500, bool)}; pool['any'] = pool['on'] | (rng.random(500) < 0.4); g, mine = rng.integers(0, 3, 500), np.repeat([0, 1, 2], [20, 100, 5])
    pick, fill = F.draw(pool, g, mine, np.array([1.0, 1.0, 3.0]), rng); n = [(np.bincount(g[i], minlength=3) + np.bincount(mine[fill], minlength=3)).tolist() for i in pick.values()]; assert n == [[20, 100, 15]] * 3
