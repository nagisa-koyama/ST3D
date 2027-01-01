"""tools/analysis/pcseg_gpu_scaling.py (experiments_md episodes/20270101_03 §6): the layouts train on the same clouds."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'analysis'))
from pcseg_gpu_scaling import InMemory, share  # noqa: E402


def test_the_ranks_hold_a_group_once():
    group = list(range(100, 112))
    parts = [share(group, r, 2) for r in range(2)]
    assert [len(p) for p in parts] == [6, 6] and sorted(parts[0] + parts[1]) == group
    assert share(group, 0, 1) == group


def test_an_uneven_split_is_refused():
    with pytest.raises(ValueError):
        share(list(range(7)), 0, 2)


def test_the_batches_repeat_in_order_for_the_asked_steps():
    ld = InMemory(['a', 'b', 'c'], 7)
    assert list(ld) == list('abcabca') and len(ld) == 7
