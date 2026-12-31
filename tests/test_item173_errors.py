"""Item 173's error analysis: the added height corrections move only what they name, and the reading needs both seeds."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'


@pytest.fixture(scope='module')
def mod():
    keep = {k: sys.modules.pop(k, None) for k in ('item176_pl_errors', 'item173_errors')}
    sys.path[:0] = [str(TOOLS), str(TOOLS / 'analysis')]
    m = importlib.import_module('item173_errors')
    yield m
    for k, v in keep.items():                  # item 176's own test must see the module without this item's rows
        sys.modules.pop(k, None)
        if v is not None:
            sys.modules[k] = v
    del sys.path[:2]


def frame(m):
    db = np.array([[10., 2., -0.8, 4., 1.8, 1.4, 0.3]])
    gb = np.array([[10.2, 2.1, -1.0, 4.4, 1.9, 1.6, 0.3]])
    d = dict(name=np.array(['Car']), dimensions=db[:, [3, 5, 4]].copy(), location=np.array([[-2., 0.8 + 0.7, 10.]]),
             rotation_y=np.array([-0.3 - np.pi / 2]))
    return db, gb, d


def test_height_corrections_move_the_height_alone(mod):
    db, gb, d = frame(mod)
    iou = np.array([[0.8]])
    z = mod.m176.corrected(d, db, gb, iou, 'z')
    np.testing.assert_allclose(z['dimensions'], d['dimensions'])
    np.testing.assert_allclose(z['location'] - d['location'], [[0, 0.2, 0]], atol=1e-9)          # camera y points down
    zh = mod.m176.corrected(d, db, gb, iou, 'zh')
    np.testing.assert_allclose(zh['dimensions'], [[4., 1.6, 1.8]])
    np.testing.assert_allclose(zh['location'][0, 1], 1.0 + 0.8)                                   # the label's bottom
    rest = mod.m176.corrected(d, db, gb, iou, 'lwxy')
    np.testing.assert_allclose(rest['dimensions'], [[4.4, 1.4, 1.9]])
    np.testing.assert_allclose(rest['location'], [[-2.1, 1.5, 10.2]])


def test_a_part_explains_the_gap_only_at_both_seeds(mod):
    assert mod.explains([-14., -16.], [-3., 2.])
    assert not mod.explains([-14., -16.], [-3., -9.])


def test_six_rows_and_the_corrections_reach_item_176(mod):
    assert mod.m176.ROWS == ['dts_start', 'dts_666', 'dts_667', 'our_start', 'our_666', 'our_667']
    assert set(mod.m176.FIXES) >= {'z', 'zh', 'lwxy'} and set(mod.m176.FIXES) - {'fp', 'miss'} <= set(mod.m176.PARTS)
