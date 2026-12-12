import os
import sys

import numpy as np

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_xtask_seg_class_terms as T  # noqa: E402


def _mat(errors):
    """Three classes, 100 points each; errors[i] points of class i called class (i + 1) % 3."""
    m = np.zeros((3, 3), dtype=np.int64)
    for i, e in enumerate(errors):
        m[i, i] = 100 - e
        m[i, (i + 1) % 3] = e
    return m


def test_class_terms_are_the_reference_minus_the_arm_in_points(monkeypatch):
    monkeypatch.setattr(T.R, 'DROPPED', ('c',))
    names = ['a', 'b', 'c']
    ref, arm = _mat([0, 0, 0]), _mat([50, 0, 0])
    out = T.class_terms([ref, None], [arm, arm], names)
    assert set(out) == {'a', 'b'}                                   # the dropped class is not a term
    iou_a = 50 / (100 + 0 + 50 - 50) * 100                         # class a: 50 right, 50 missed, nothing else called a
    iou_b = 100 / (100 + 50) * 100                                 # class b: 50 points of a called b
    assert np.isclose(out['a'][0], 100 - iou_a) and np.isclose(out['b'][0], 100 - iou_b)
    assert out['a'][1] is None                                     # a missing matrix stays missing


def test_mean_of_is_none_unless_every_seed_is_there():
    assert T.mean_of([1.0, 2.0, 3.0]) == 2.0
    assert T.mean_of([1.0, None, 3.0]) is None


def test_terms_use_the_declared_references():
    assert T.TERMS['term_a1'][1:] == ('gt', None, 'gap_64_to_gt')
    assert T.TERMS['term_a3'][1:] == ('64', None, 'gap_gt_to_64')
    assert T.TERMS['term_b1'][1:] == ('gt', 'b0', 'gap_64_to_gt')
