"""T05 §5 item 138 (h): the P_s->P_f row at the method rule's depth differs from its parent (29327 / 29602) only in
MAX_SWEEPS (4 -> 2) and the voxel limit (250,000 -> 150,000, train and test)."""
import copy
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
import _init_path  # noqa: F401,E402

NEW = 'cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml'
OLD = 'cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep.yaml'


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(cwd)


def voxel_step(block):
    steps = [s for s in block.DATA_PROCESSOR if s.NAME == 'transform_points_to_voxels']
    assert len(steps) == 1
    return steps[0]


def test_rule_values():
    c = load(NEW)
    assert c.DATA_CONFIG.MAX_SWEEPS == 2
    v = voxel_step(c.DATA_CONFIG)
    assert v.MAX_NUMBER_OF_VOXELS == {'train': 150000, 'test': 150000}
    assert list(v.VOXEL_SIZE) == [0.1, 0.1, 0.15]
    assert c.DATA_CONFIG.GT_BOXES_MOTION_COMPENSATION is True
    assert c.OPTIMIZATION.NUM_EPOCHS == 115


def test_differs_from_parent_only_in_depth_and_limit():
    new, old = load(NEW), load(OLD)
    assert old.DATA_CONFIG.MAX_SWEEPS == 4
    assert voxel_step(old.DATA_CONFIG).MAX_NUMBER_OF_VOXELS == {'train': 250000, 'test': 250000}
    a, b = copy.deepcopy(dict(new)), copy.deepcopy(dict(old))
    for d in (a, b):
        d.pop('_BASE_CONFIG_', None)  # records the parent's own path; not a setting
        d['DATA_CONFIG'] = dict(d['DATA_CONFIG'])
        d['DATA_CONFIG'].pop('MAX_SWEEPS')
        d['DATA_CONFIG']['DATA_PROCESSOR'] = [dict(s) for s in d['DATA_CONFIG']['DATA_PROCESSOR']]
        for s in d['DATA_CONFIG']['DATA_PROCESSOR']:
            s.pop('MAX_NUMBER_OF_VOXELS', None)
    assert a == b
