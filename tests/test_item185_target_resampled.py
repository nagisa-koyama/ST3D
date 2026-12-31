"""Item 185: the resampled target cloud keeps the single cloud's count in every range bin and draws every accumulated point alike."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT))
import _init_path  # noqa: F401,E402
from analysis.item185_target_resampled import BIN, inside, thin_to  # noqa: E402

PCR, SHIFT = [-75.2, -75.2, -2, 75.2, 75.2, 4], [0.0, 0.0, 1.75]


def cloud(rng, n):
    r, a = rng.uniform(1, 90, n), rng.uniform(-np.pi, np.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(-6, 4, n), rng.random(n)], 1).astype(np.float32)


def bins(p):
    return np.bincount(np.floor(np.hypot(p[:, 0], p[:, 1]) / BIN).astype(int), minlength=80)


def test_single_cloud_is_returned_whole():
    one = cloud(np.random.default_rng(0), 4000); got = thin_to(one, one, SHIFT, PCR, np.random.default_rng(1))
    assert np.array_equal(got, one[inside(one, SHIFT, PCR)])


def test_counts_per_bin_and_even_draw():
    rng = np.random.default_rng(2); one = cloud(rng, 4000); past = cloud(rng, 24000); past[:, 3] += 10; acc = np.concatenate([one, past])
    got = thin_to(one, acc, SHIFT, PCR, np.random.default_rng(3))
    assert np.array_equal(bins(got), bins(one[inside(one, SHIFT, PCR)])) and inside(got, SHIFT, PCR).all()
    assert len(np.unique(got, axis=0)) == len(got) and abs((got[:, 3] >= 10).mean() - 24 / 28) < 0.03      # the past makes 6 of 7 clouds
    again = thin_to(one, acc, SHIFT, PCR, np.random.default_rng(3)); assert np.array_equal(got, again)


def test_bins_empty_in_the_single_cloud_stay_empty():
    rng = np.random.default_rng(4); one, past = cloud(rng, 3000), cloud(rng, 9000); one = one[np.hypot(one[:, 0], one[:, 1]) < 30]
    got = thin_to(one, np.concatenate([one, past]), SHIFT, PCR, rng); assert np.hypot(got[:, 0], got[:, 1]).max() < 30


def test_a_wrong_first_block_is_refused():
    rng = np.random.default_rng(5); one, past = cloud(rng, 100), cloud(rng, 100)
    with pytest.raises(AssertionError):
        thin_to(one, np.concatenate([past, one]), SHIFT, PCR, rng)
