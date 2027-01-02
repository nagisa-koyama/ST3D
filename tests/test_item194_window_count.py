"""Known answers for tools/analysis/item194_window_count.py (experiments_md 20261003_05 §5 item 194)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import _init_path  # noqa: F401,E402
import item194_window_count as w  # noqa: E402


@pytest.mark.parametrize('z2,want', [(0.50, (10, 2, 10, 2, 5, 1.6, 0.0, 1.0, 0.0)),     # second line three layers up: outside every window
                                     (0.20, (10, 2, 10, 2, 5, 1.6, 2.6, 2.0, 1.0))])    # in the next layer: inside every window
def test_two_lines_of_five_cells(z2, want):
    x = np.arange(5) * 0.1 + 0.05
    xyz = np.concatenate([np.c_[x, np.full(5, 0.05), np.full(5, z)] for z in (0.05, z2)])
    assert w.car_stats(xyz, np.repeat([0, 1], 5), np.ones(10, bool), np.zeros(3), 1) == pytest.approx(want)
