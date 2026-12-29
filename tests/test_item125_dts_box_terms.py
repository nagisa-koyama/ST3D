"""CPU tests for tools/analysis/item125_dts_box_terms.py (experiments_md T05 §5 item 125)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item125_dts_box_terms as T  # noqa: E402

G = np.array([0.0, 1.6, 20.0, 3.9, 1.5, 1.6, 0.1])          # camera box (x, y_bottom, z, l, h, w, ry)


def r(loss, **S):
    base = {c: 0.0 for c in T.SINGLES + ('vertical', 'lhw')}
    base.update(S)
    return {'loss': loss, 'S': base}


def test_reading1_words():
    assert T.reading1([r(0.3, height=0.7), r(0.2, height=0.6)]) == 'height accounts for the loss'
    assert T.reading1([r(0.3, height=0.7), r(0.2, lw=0.6)]) == T.NO_SINGLE
    assert T.reading1([r(0.3, height=0.4, lhw=0.6), r(0.2, lw=0.4, lhw=0.55)]) == 'the size together accounts for the loss'
    assert T.reading1([r(0.3, bottom=0.3, vertical=0.6), r(0.2, height=0.3, vertical=0.5)]) == \
        'the vertical terms together account for the loss'
    assert T.reading1([r(0.3, height=0.9), r(0.04, height=0.9)]) == T.NOT_HELD
    assert T.reading1([r(0.3, height=0.9), None]) == 'not read'


def test_released_size_offsets_restore_a_box_that_is_too_large_by_them():
    P = G.copy()
    P[3] += 0.75; P[5] += 0.34; P[4] += 0.2
    pairs = {('f', 0): (P, G)}
    assert T.with_size_offset(pairs) == 1.0
    assert T.with_size_offset(pairs, res=(0.0, 0.0, 0.0)) == 0.0      # as-is the box fails 3D IoU 0.7


def test_metric_errors_signs():
    P = G.copy()
    P[1] -= 0.2                                                       # camera y points down: bottom 0.2 m higher
    P[4] += 0.3
    e = T.metric_errors({('f', 0): (P, G)})
    assert abs(e['bottom_up'] - 0.2) < 1e-9 and abs(e['dh'] - 0.3) < 1e-9 and e['dl'] == 0.0


def test_every_comparison_names_rows_that_exist():
    for comps in T.COMPARISONS.values():
        for a, b in comps:
            assert a in T.FILES and b in T.FILES


def test_only_d0_enters_by_identity():
    assert set(T.IDENTITY) == {('D0', 0)}
