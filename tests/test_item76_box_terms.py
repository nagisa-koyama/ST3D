"""Item 76's words (tools/analysis/item76_box_terms.py; experiments_md 20261003_05 §5 item 76): item 60g''s reading 1 worded for
a gain over three seeds, and the class of each word. Run from the repo root."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import item76_box_terms as m  # noqa: E402


def seed(gain=0.2, **s):
    S = dict(height=0.0, bottom=0.0, vertical=0.0, lw=0.0, lhw=0.0, centre=0.0, heading=0.0)
    S.update(s)
    return {'loss': gain, 'S': S}


def test_gain_words_and_classes():
    w = m.gain_word([seed(lw=0.6, lhw=0.7)] * 3, 'near')
    assert w == 'lw carries the near 3D gain' and m.word_class(w) == 'size'
    w = m.gain_word([seed(height=0.55)] * 3, 'far')
    assert w == 'height carries the far 3D gain' and m.word_class(w) == 'size'
    w = m.gain_word([seed(bottom=0.8, vertical=0.9)] * 3, 'near')
    assert m.word_class(w) == 'vertical position'
    w = m.gain_word([seed(height=0.3, bottom=0.3, vertical=0.6)] * 3, 'near')
    assert w == 'the vertical terms together carry it' and m.word_class(w) == 'vertical position'
    w = m.gain_word([seed(lw=0.3, height=0.3, lhw=0.6)] * 3, 'near')
    assert w == 'the size together carries it' and m.word_class(w) == 'size'
    w = m.gain_word([seed(centre=0.7)] * 3, 'far')
    assert m.word_class(w) == 'placement'


def test_seeds_must_agree_and_a_small_gain_is_not_carried():
    w = m.gain_word([seed(lw=0.6), seed(lw=0.6), seed(height=0.6)], 'near')
    assert w == m.g2.NO_SINGLE and m.word_class(w) is None
    w = m.gain_word([seed(lw=0.9), seed(gain=0.03, lw=0.9), seed(lw=0.9)], 'near')
    assert w == 'the paired boxes do not carry the gain' and m.word_class(w) is None
    assert m.gain_word([None, seed(), seed()], 'near') == 'not read'


def test_the_comparisons_name_the_rows_of_items_75_and_69():
    assert m.COMPARISONS == [('item75', 'own', 'share'), ('item69', 'rs1', 'G_r'), ('item69', 'rs1', 'aff_all')]
    assert m.SEEDS == (666, 667, 668)
