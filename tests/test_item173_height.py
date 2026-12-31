"""Item 173's height table: the four errors of a box in height."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item173_height as m  # noqa: E402


def test_errors():
    gt = np.array([[10., 0., -1.0, 4., 1.8, 1.5, 0.]])
    taller_up = gt + [[0, 0, 0.05, 0, 0, 0.10, 0]]               # grows at the top alone
    raised = gt + [[0, 0, 0.09, 0, 0, 0., 0]]
    np.testing.assert_allclose(m.errors(taller_up, gt), [[0.10, 0.05, 0.10, 0.0]], atol=1e-9)
    np.testing.assert_allclose(m.errors(raised, gt), [[0., 0.09, 0.09, 0.09]], atol=1e-9)
