"""lattice_swap.eval_range_keep, the EVAL_FACTOR_SWAP of the Waymo and PandaSet loaders (experiments_md 20261003_05 §5 item 133
M, evaluation only). Rate 1 is the identity exactly; the cut is fixed per frame key; the kept share follows the per-bin rates;
radii beyond the last edge take the last rate (sample_points_hist_based clips them into its last bin); only RANGE_KEEP is taken."""
import numpy as np
import pytest
from easydict import EasyDict

from pcdet.datasets.lattice_swap import eval_range_keep

EDGES = [round(1.5 * k, 1) for k in range(51)]


def cloud(n=20000, seed=0, rmax=90.0):
    rng = np.random.default_rng(seed)
    r, a = rng.uniform(0, rmax, n), rng.uniform(-np.pi, np.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(-2, 4, n), rng.uniform(0, 1, n)], 1).astype(np.float32)


def cfg(rate):
    return EasyDict({'RANGE_KEEP': {'EDGES': EDGES, 'RATE': list(rate)}})


def test_rate_one_is_the_identity_exactly():
    p = cloud()
    out = eval_range_keep(p, cfg([1.0] * 50), 'seq/00')
    assert out.shape == p.shape and np.array_equal(out, p)


def test_same_frame_same_cut_other_frame_other_cut():
    p = cloud()
    a = eval_range_keep(p, cfg([0.3] * 50), 'seq/07')
    b = eval_range_keep(p, cfg([0.3] * 50), 'seq/07')
    c = eval_range_keep(p, cfg([0.3] * 50), 'seq/08')
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_kept_share_follows_the_rates_and_the_last_edge_is_open():
    p = cloud(200000, seed=1)
    rate = np.linspace(0.05, 0.95, 50)
    out = eval_range_keep(p, cfg(rate), 'seq/11')
    r = np.hypot(p[:, 0], p[:, 1])
    b = np.clip(np.searchsorted(np.asarray(EDGES), r, side='right') - 1, 0, 49)
    expected = rate[b].mean()
    assert abs(len(out) / len(p) - expected) < 0.01
    ro = np.hypot(out[:, 0], out[:, 1])
    beyond = (r >= 75.0).sum()
    assert beyond > 1000 and abs((ro >= 75.0).sum() / beyond - rate[-1]) < 0.03   # beyond 75 m: the last rate, not dropped
    assert np.all(np.isin(out.view([('', out.dtype)] * 4), p.view([('', p.dtype)] * 4)))   # a subset, rows untouched


@pytest.mark.parametrize('bad', [{'RING_THIN': {'MODE': 'pattern'}}, {'RANGE_KEEP': {'EDGES': EDGES, 'RATE': [0.5] * 50},
                                                                      'RING_THIN': {'MODE': 'pattern'}}])
def test_only_range_keep(bad):
    with pytest.raises(AssertionError):
        eval_range_keep(cloud(100), EasyDict(bad), 'seq/00')


def test_bad_rates_refused():
    with pytest.raises(AssertionError):
        eval_range_keep(cloud(100), cfg([0.5] * 49), 'seq/00')
    with pytest.raises(AssertionError):
        eval_range_keep(cloud(100), cfg([1.5] + [0.5] * 49), 'seq/00')
