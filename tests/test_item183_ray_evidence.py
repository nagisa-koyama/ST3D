"""Item 183: the firing shares of a solid box, an empty box and a hidden box, and the out-of-half re-scoring."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item183_ray_evidence as M

BOX = np.array([30, 0, -1.0, 4, 2, 1.5, 0.])
IX = {k: M.NAMES.index(k) - 7 for k in M.NAMES[7:]}


def scan(range_of):
    A, E = np.meshgrid(np.radians(np.arange(-6, 6, .2)), np.radians(np.arange(-4, 1, .2))); d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], 2)
    ok, lo, _ = M.C.ray_box(d.reshape(-1, 3), BOX); r = range_of(ok.reshape(A.shape), lo.reshape(A.shape)); return np.arctan2(d[..., 1], d[..., 0]), d, r, d * r[..., None]


def test_solid_empty_hidden_and_silent_boxes():
    f = M.ray_features(*scan(lambda ok, lo: np.where(ok, lo + .1, 60.)), BOX)
    assert f[IX['hit']] == 1 and f[IX['body_hit']] == 1 and f[IX['behind']] == 0 and f[IX['occ']] == 0 and f[IX['depth_mean']] < .2
    f = M.ray_features(*scan(lambda ok, lo: np.full(ok.shape, 60.)), BOX); assert f[IX['behind']] == 1 and f[IX['body_behind']] == 1 and np.isnan(f[IX['depth_mean']])
    f = M.ray_features(*scan(lambda ok, lo: np.full(ok.shape, 10.)), BOX); assert f[IX['occ']] == 1 and f[IX['n_ray']] == 0 and np.isnan(f[IX['hit']])
    f = M.ray_features(*scan(lambda ok, lo: np.full(ok.shape, np.nan)), BOX); assert f[IX['none']] == 1 and f[IX['body_none']] == 1


def test_names_match_the_vector():
    assert len(M.NAMES) == 7 + 15 and M.SETS['R'] == M.NAMES


def test_rescoring_never_uses_its_own_half():
    pytest.importorskip('sklearn')
    rng = np.random.default_rng(0); n = 4000; X = rng.random((n, len(M.NAMES))); half = np.arange(n) % 2; y = X[:, 0] > .5
    p = M.rescore(X, y, half, ['score']); assert ((p > .5) == y).mean() > .95
    y2 = np.where(half == 0, y, ~y); p = M.rescore(X, y2, half, ['score']); assert ((p > .5) == y2).mean() < .05      # each half is scored by the other half's fit
