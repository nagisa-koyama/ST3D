"""Item 160a (experiments_md T05 §5): the x1 IA-SSD scan-pattern and random-downsampling runs scored on their own sensors.

The scoring config of each sensor must hold the rows' own MODEL (x1), the evaluation block Table 3's x4 rows were scored
with, and on PandaSet-64 differ from item 98's scoring config in NPOINT_LIST only.
"""
import copy
import os
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/'
PC = 'cfgs/da-ieee-access-pointrcnn/'
X1 = [[4096], [1024], [512], [256], [-1], [256]]
SENSORS = {
    'W': (A + 'item97/iassd-pb-evalonly-on-waymo.yaml', A + 'item98/iassd-x4-pb-evalonly-on-waymo.yaml', 180224,
          [A + 'item156/iassd-ringpattern-pb20480-waymo2nuscenes.yaml', PC + 'iassd-ringpattern-pb-waymo2nuscenes.yaml',
           A + 'item112/iassd-latcount-pb-waymo2nuscenes.yaml']),
    'P64': (A + 'item160/iassd-pb-evalonly-on-pandar64.yaml', A + 'item98/iassd-x4-pb-evalonly-on-pandar64.yaml', 114688,
            [A + 'item156/iassd-ringpattern-pb24576-pandaset2nuscenes.yaml', PC + 'iassd-ringpattern-pb-pandaset2nuscenes.yaml',
             A + 'item112/iassd-latcount-pb-pandaset2nuscenes.yaml']),
}


def load(rel):
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        cfg = EasyDict()
        cfg_from_yaml_file(rel, cfg)
    finally:
        os.chdir(cwd)
    return cfg


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


@pytest.mark.parametrize('sensor', sorted(SENSORS))
def test_scoring_config_is_the_rows_network_on_table_3s_evaluation_block(sensor):
    cfg_rel, x4_rel, budget, rows = SENSORS[sensor]
    cfg, x4 = plain(load(cfg_rel)), plain(load(x4_rel))
    assert cfg['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] == X1
    assert cfg['DATA_CONFIG_TAR'] == x4['DATA_CONFIG_TAR']
    steps = [s for s in cfg['DATA_CONFIG_TAR']['DATA_PROCESSOR'] if s['NAME'] == 'sample_points']
    assert len(steps) == 1 and steps[0]['NUM_POINTS']['test'] == budget
    for row in rows:
        r = plain(load(row))
        assert r['MODEL'] == cfg['MODEL'], row
        assert r['CLASS_NAMES'] == cfg['CLASS_NAMES'], row


def test_pandar64_scoring_config_changes_the_network_width_only():
    cfg, x4 = plain(load(SENSORS['P64'][0])), plain(load(SENSORS['P64'][1]))
    x4 = copy.deepcopy(x4)
    x4['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] = X1
    assert cfg == x4
