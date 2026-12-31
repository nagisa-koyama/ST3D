"""Item 173's shift check: the reading, the share of the shift that is not followed, and the rows that reach item 176."""
import importlib
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
NAMES = ('item176_pl_errors', 'item173_errors', 'item173_shift')


@pytest.fixture(scope='module')
def mod():
    keep = {k: sys.modules.pop(k, None) for k in NAMES}
    sys.path[:0] = [str(TOOLS), str(TOOLS / 'analysis')]
    m = importlib.import_module('item173_shift')
    yield m
    for k, v in keep.items():
        sys.modules.pop(k, None)
        if v is not None:
            sys.modules[k] = v
    del sys.path[:2]


def test_share_and_verdict(mod):
    assert mod.absolute_share(0.09, 0.09 - 0.156) == pytest.approx(1.0)      # an absolute height: the boxes stay, the cloud moves up
    assert mod.absolute_share(0.09, 0.09) == pytest.approx(0.0)              # a relative height: the boxes move with the points
    assert mod.verdict(0.09, 0.04) == 'EXPLAINS' and mod.verdict(0.09, -0.04) == 'EXPLAINS'
    assert mod.verdict(0.09, 0.05) == 'does not explain' and mod.verdict(0.09, -0.066) == 'does not explain'


def test_rows(mod):
    assert list(mod.m176.ROWS) == list(mod.ROWS)
    assert mod.m176.PAIRS[mod.PAIR]['rows']['our_start_1.600'][0] == 44934 and mod.ROWS['dts_start_1.600'][0] == 44931
    assert 'z' in mod.m176.FIXES
