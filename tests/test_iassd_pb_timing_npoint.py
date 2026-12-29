"""Item 98 (experiments_md T05 §5 item 98): iassd_pb_timing.py's opt-in --npoint_list, which times a block's own PB chain
under the grid's x4 network. The override must change NPOINT_LIST only, give exactly the x4 oracle's MODEL, keep the arms
checked against the file's own MODEL, and refuse a list of another shape."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
X4 = [[16384], [4096], [2048], [1024], [-1], [1024]]
X1_CFG = 'cfgs/da-ieee-access-pointrcnn/iassd-sourceonly-pb-waymo2nuscenes.yaml'
X4_CFG = 'cfgs/da-ieee-access-analysis/item98/iassd-x4-sourceonly-pb-waymo2nuscenes.yaml'


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.chdir(TOOLS)
    for p in (str(TOOLS), str(TOOLS / 'analysis')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import _init_path  # noqa: F401
    import iassd_pb_timing as m
    return m


def test_override_gives_the_x4_oracle_model_and_keeps_the_own_model(tool):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    built, own = tool._model_cfg(X1_CFG, X4)
    x1 = cfg_from_yaml_file(X1_CFG, EasyDict())
    x4 = cfg_from_yaml_file(X4_CFG, EasyDict())
    assert built.MODEL == x4.MODEL                       # what is timed is the oracle's network
    assert own == x1.MODEL and own != built.MODEL        # arms are still checked against the file's own MODEL
    assert list(own.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == [[4096], [1024], [512], [256], [-1], [256]]


def test_no_override_changes_nothing(tool):
    built, own = tool._model_cfg(X1_CFG)
    assert built.MODEL == own


@pytest.mark.parametrize('bad', [X4[:5], [[16384], [4096], [2048], [-1], [1024], [1024]], [[16384, 1], [4096], [2048],
                                                                                          [1024], [-1], [1024]]])
def test_refuses_a_list_of_another_shape(tool, bad):
    with pytest.raises(AssertionError):
        tool._model_cfg(X1_CFG, bad)
