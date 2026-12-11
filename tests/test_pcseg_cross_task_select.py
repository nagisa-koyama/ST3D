"""Cross-task model selection (experiments_md episodes/20261212_01): the statistic, its label-freedom, the baselines and
the declared readings."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, 'tools', 'analysis'), os.path.join(ROOT, 'tools'), ROOT):
    sys.path.insert(0, p)
import pcseg_cross_task_select as X  # noqa: E402

NL = len(X.GRID) + 1


def counts(level, s, y, b, nb=3):
    """(bins, levels, S, Y) as one_sequence counts them; y in 0, 1, 2 (ignored)."""
    return np.bincount((b * NL + level) * 6 + 3 * s + y, minlength=nb * NL * 6).reshape(nb, NL, 2, 3)


def test_level_is_the_best_covering_box_at_every_threshold():
    rng = np.random.default_rng(0)
    inside, scores = rng.random((6, 400)) < 0.3, np.array([0.03, 0.05, 0.3, 0.31, 0.89, 0.95])
    level = X.score_level(inside, scores)
    for k, t in enumerate(X.GRID):
        np.testing.assert_array_equal(level > k, inside[scores >= t].any(0))
    assert (X.score_level(np.zeros((0, 5), bool), []) == 0).all()


def test_the_point_cone_is_the_box_cone():
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    boxes = np.random.default_rng(7).uniform(-75, 75, (5000, 7))
    np.testing.assert_array_equal(X.in_cone(boxes), np.asarray(fov_mask(boxes, 60.0, 0.0), bool))
    assert 0.12 < X.in_cone(boxes).mean() < 0.21


def test_phi_by_threshold_is_pearson_and_zero_for_a_constant():
    rng = np.random.default_rng(1)
    level, s = rng.integers(0, NL, 3000), rng.integers(0, 2, 3000)
    level[s == 1] = np.minimum(level[s == 1] + 3, NL - 1)
    h = counts(level, s, np.zeros(3000, int), np.zeros(3000, int), 1)[0].sum(-1)
    got = X.phi_by_threshold(h)
    for k in range(len(X.GRID)):
        assert got[k] == pytest.approx(np.corrcoef(level > k, s)[0, 1])
    empty = np.zeros((NL, 2))
    empty[0] = 900, 100                                   # a detector that predicts nothing
    assert (X.phi_by_threshold(empty) == 0).all()
    full = np.zeros((NL, 2))
    full[-1] = 900, 100                                   # one that covers everything
    assert (X.phi_by_threshold(full) == 0).all()


def test_the_statistic_does_not_read_the_annotations():
    rng = np.random.default_rng(2)
    level, s, b = rng.integers(0, NL, 5000), rng.integers(0, 2, 5000), rng.integers(0, 3, 5000)
    a = X.statistic(counts(level, s, rng.integers(0, 3, 5000), b).sum(-1))
    c = X.statistic(counts(level, s, np.full(5000, 2), b).sum(-1))       # every annotation ignored
    assert a == c


def test_read_class_label_free_criteria_survive_other_annotations():
    rng = np.random.default_rng(3)
    K, runs = 5, ['a', 'a', 'b', 'c', 'd']
    lev, seg, b = rng.integers(0, NL, (K, 4000)), rng.integers(0, 2, (len(X.PARTNERS), 4000)), rng.integers(0, 3, 4000)
    gram = (rng.integers(1, 50, (K, K, 3)), np.full((K, 3), 400), np.array([4000, 4000, 4000]))
    res = []
    for y in (rng.integers(0, 3, 4000), rng.integers(0, 2, 4000)):
        h = np.stack([[counts(lev[k], s, y, b) for s in seg] for k in range(K)])
        res.append(X.read_class(0, 'Car', h, gram, [[float(k), 0.0] for k in range(K)], [0.1] * K, runs, K)['criteria'])
    for name in res[0]:
        assert (res[0][name]['value'] == res[1][name]['value']) == (name != 'A_Y'), name


def test_product_rule_and_shared_errors():
    rng = np.random.default_rng(4)
    n = 400000
    y = (rng.random(n) < 0.1).astype(int)
    d = np.where(y == 1, rng.random(n) < 0.8, rng.random(n) < 0.02).astype(int)
    s = np.where(y == 1, rng.random(n) < 0.6, rng.random(n) < 0.05).astype(int)
    ds, dy, sy, k = X.kappa(counts(d * (NL - 1), s, y, np.zeros(n, int), 1)[..., :2], 5)
    assert k[0] == pytest.approx(1.0, abs=0.02) and ds[0] == pytest.approx(dy[0] * sy[0], abs=0.01)
    assert dy[0] == pytest.approx(np.corrcoef(d, y)[0, 1]) and sy[0] == pytest.approx(np.corrcoef(s, y)[0, 1])
    s2 = np.where(rng.random(n) < 0.5, d, s)                # half of the time the second task repeats the first
    assert X.kappa(counts(d * (NL - 1), s2, y, np.zeros(n, int), 1)[..., :2], 5)[3][0] > 1.15


def test_the_order_follows_the_detector_although_the_partner_is_poor():
    rng = np.random.default_rng(5)
    n = 300000
    y, b = (rng.random(n) < 0.1).astype(int), rng.integers(0, 3, n)
    s = np.where(y == 1, rng.random(n) < 0.4, rng.random(n) < 0.1).astype(int)
    v = []
    for hit in (0.3, 0.5, 0.7, 0.9):
        d = np.where(y == 1, rng.random(n) < hit, rng.random(n) < 0.02).astype(int)
        v.append(X.statistic(counts(d * (NL - 1), s, y, b).sum(-1))[0])
    assert v == sorted(v)


def test_an_empty_bin_counts_as_zero():
    h = np.zeros((3, NL, 2))
    h[0, 0, 0], h[0, -1, 1] = 900, 100                    # perfect in one bin, no such points in the others
    h[1:, 0, 0] = 500
    assert X.statistic(h)[0] == pytest.approx(1 / 3)


def test_same_task_leaves_out_the_own_training():
    n11 = np.full((3, 3, 1), 10.0)
    n11[0, 1] = n11[1, 0] = 100                           # two variants of one training agree perfectly
    n1, n = np.full((3, 1), 100.0), np.array([1000.0])
    c = X.same_task(n11, n1, n, ['a', 'a', 'b'])
    np.testing.assert_allclose(c, 0.0, atol=1e-12)        # 10 of 100 is chance


def test_readings():
    assert X.verdict(0.7, 2.0) == 'selects' and X.verdict(0.69, 2.01) == 'does not select'
    assert 'more than 2 AP' in X.verdict(0.9, 2.5) and 'weak' in X.verdict(0.2, 0.0)
    assert X.regret([0.1, 0.9, 0.5], [70, 78, 80]) == 2
    assert X.pairs_right([1, 2, 3], [70, 73, 72], 2, 5) == (2, 2) and X.pairs_right([1, 2, 3], [70, 73, 72], 0, 2) == (0, 1)
    assert X.spearman([1, 1, 1], [1, 2, 3]) == 0.0 and X.spearman([1, 2, 3], [10, 20, 25]) == pytest.approx(1)


def test_bootstrap_draws_whole_trainings():
    ap = np.arange(12.0)
    lo, mid, hi = X.rho_difference(ap, -ap, ap, np.repeat(list('abcdef'), 2), draws=200)
    assert [lo, mid, hi] == pytest.approx([2, 2, 2])
    assert X.rho_difference(ap, ap, ap, np.repeat(list('abcdef'), 2), draws=50) == [0, 0, 0]


def test_a_candidate_without_boxes_is_the_worst_by_entropy():
    h = np.random.default_rng(6).integers(1, 9, (3, len(X.PARTNERS), 3, NL, 2, 3))
    gram = (np.ones((3, 3, 3)), np.full((3, 3), 5.0), np.full(3, 50.0))
    e = X.read_class(0, 'Car', h, gram, [[1., 0.], [2., 0.], [3., 0.]], [float('nan'), 0.3, 0.2], list('abc'), 3)['criteria']['E']
    assert e['pick'] == 2 and e['rho'] == pytest.approx(1)


def test_entropy_is_highest_at_one_half():
    assert X.entropy([0.5]) > X.entropy([0.1]) == pytest.approx(X.entropy([0.9])) and np.isnan(X.entropy([]))


def test_the_candidate_list():
    runs = [r for _, r, _ in X.CANDIDATES]
    assert len(X.CANDIDATES) == 40 and len(set(runs)) == 28                # 20261212_01 §3
    assert not set(runs) & {r for _, r, _ in X.ORACLES}
    assert X.CANDIDATES[0][1] == 'u2i837pw' and X.CANDIDATES[3][1] == '1v4pelr3'      # the procedure check's rows
