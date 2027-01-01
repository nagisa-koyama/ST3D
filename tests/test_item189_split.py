"""Item 189: the split of a cost over groups of cars adds up, and every row points at its own predictions."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO))
import analysis.item189_split as S  # noqa: E402


def test_split_adds_up_to_the_total():
    r = np.random.default_rng(0); a, b, m = r.random(500), r.random(500), r.random(500) < 0.3; q = S.split(a, b, {'all': np.ones(500, bool), 'in': m, 'out': ~m})
    assert abs(q['in'] + q['out'] - q['all']) < 1e-9 and abs(q['all'] - 100 * (a.mean() - b.mean())) < 1e-9


def test_rows_are_distinct_and_the_bounds_are_the_rows():
    assert len({str(f) for f, _ in S.ROWS.values()}) == 8
    text = (REPO / 'tools/cfgs/da-ieee-access-analysis/factorswap-n2w/centerpoint-factorswap-n2w-r12-classlength.yaml').read_text(); assert str(S.MIN) in text and str(S.MAX) in text
