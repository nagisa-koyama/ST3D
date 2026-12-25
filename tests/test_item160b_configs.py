"""Item 160b (experiments_md T05 §5 item 160): Table 3's IA-SSD scan-pattern runs (item 98's x4 network) on Waymo and
Pandar64 at their control's point budget. Each new config must be its x4 scan-pattern row (38482 / 39299, 38612 / 39301) with ONE
change, the training block's sample_points budget, equal to the budget of the control it is read against."""
import copy
import os
import sys
from pathlib import Path

from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

A98 = 'cfgs/da-ieee-access-analysis/item98/'
A160 = 'cfgs/da-ieee-access-analysis/item160/'
# new config -> (x4 scan-pattern row P, its budget, x4 equal-density control L, the common budget)
ROWS = {
    'iassd-x4-ringpattern-pb20480-waymo2nuscenes': ('iassd-x4-ringpattern-pb-waymo2nuscenes', 16384,
                                                    'iassd-x4-latcount-pb-waymo2nuscenes', 20480),
    'iassd-x4-ringpattern-pb24576-pandaset2nuscenes': ('iassd-x4-ringpattern-pb-pandaset2nuscenes', 20480,
                                                       'iassd-x4-latcount-pb-pandaset2nuscenes', 24576),
}
X4_NPOINT = [[16384], [4096], [2048], [1024], [-1], [1024]]


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def load(rel):
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        cfg = EasyDict()
        cfg_from_yaml_file(rel, cfg)
    finally:
        os.chdir(cwd)
    c = plain(cfg)
    c.pop('_BASE_CONFIG_', None)
    return c


def budgets(block):
    return [s['NUM_POINTS'] for s in block['DATA_PROCESSOR'] if s['NAME'] == 'sample_points']


def test_only_the_training_budget_differs_from_the_scan_pattern_row():
    for new, (p, old, _, common) in ROWS.items():
        a, b = load(A160 + new + '.yaml'), load(A98 + p + '.yaml')
        assert budgets(b['DATA_CONFIG']) == [{'train': old, 'test': old}], new
        assert budgets(a['DATA_CONFIG']) == [{'train': common, 'test': common}], new
        want = copy.deepcopy(b)
        for step in want['DATA_CONFIG']['DATA_PROCESSOR']:
            if step['NAME'] == 'sample_points':
                step['NUM_POINTS'] = {'train': common, 'test': common}
        assert a == want and a != b, new


def test_budget_model_and_optimizer_are_the_controls():
    for new, (_, _, l, common) in ROWS.items():
        a, ctl = load(A160 + new + '.yaml'), load(A98 + l + '.yaml')
        assert budgets(ctl['DATA_CONFIG']) == budgets(a['DATA_CONFIG']) == [{'train': common, 'test': common}], new
        assert a['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] == X4_NPOINT, new
        for key in ('MODEL', 'OPTIMIZATION', 'DATA_CONFIG_TAR', 'CLASS_NAMES'):
            assert a[key] == ctl[key], (new, key)
        assert ctl['DATA_CONFIG']['HIST_DIST_BEFORE_POINT_BUDGET'] is True, new   # the control's rate ignores the budget
