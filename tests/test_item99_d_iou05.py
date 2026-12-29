"""Item 99 (d) (tools/analysis/item99_d_iou05.py; experiments_md 20261003_05 §5 item 99): the G / S / L split and its
reading. Host python or the container."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item99_d_iou05 as m  # noqa: E402


def test_components_add_up_to_the_gain():
    c = m.components(t=50.0, t_src=49.5, e=55.0, e_src=52.0, pl=58.0)
    assert (c['O'], c['G'], c['S'], c['L']) == (-0.5, 2.5, 3.0, 3.0)
    assert abs(c['O'] + c['G'] + c['S'] + c['L'] - c['PL - T']) < 1e-12


def test_reading_needs_mean_two_and_one_sign():
    assert m.reading(2.5, 1.5) == 'present'
    assert m.reading(1.99995 * 2 - 1.87, 1.87) == 'level'   # L->N G at IoU 0.5: 1.99995
    assert m.reading(4.0, -0.5) == 'level'            # seeds disagree
    assert m.reading(-2.5, -2.1) == 'present'
