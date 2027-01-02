"""Item 156 (experiments_md T05 §5 item 156): IA-SSD's scan-pattern runs on W->N and P_s->N at their control's point budget.

Each new config must be its rule-PB scan-pattern row (30413 / 40092, 30445 / 40094) with ONE change, the training block's
sample_points budget, and that budget must equal the training budget of the equal-density control it is read against (item
112, 38634 / 40093, 38635 / 40098). MODEL (x1 NPOINT_LIST), OPTIMIZATION, CLASS_NAMES and the nuScenes eval block must be the
scan-pattern row's and the control's. The control's calibration must be measured with the budget removed on both sides, so
the reference row's budget cannot move it.
"""
import copy
import os
import sys
from pathlib import Path

from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

PC = 'cfgs/da-ieee-access-pointrcnn/'
A112 = 'cfgs/da-ieee-access-analysis/item112/'
A156 = 'cfgs/da-ieee-access-analysis/item156/'
# new config -> (scan-pattern row P, its budget, equal-density control L, the common budget)
ROWS = {
    'iassd-ringpattern-pb20480-waymo2nuscenes': ('iassd-ringpattern-pb-waymo2nuscenes', 16384,
                                                 'iassd-latcount-pb-waymo2nuscenes', 20480),
    'iassd-ringpattern-pb24576-pandaset2nuscenes': ('iassd-ringpattern-pb-pandaset2nuscenes', 20480,
                                                    'iassd-latcount-pb-pandaset2nuscenes', 24576),
}
X1_NPOINT = [[4096], [1024], [512], [256], [-1], [256]]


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
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def budget(dc):
    steps = [p for p in dc.DATA_PROCESSOR if p.NAME == 'sample_points']
    assert len(steps) == 1
    return dict(steps[0].NUM_POINTS)


def test_only_the_training_budget_differs_from_the_scan_pattern_row():
    for new, (p, old_budget, _, common) in ROWS.items():
        a, b = plain(load(A156 + new + '.yaml')), plain(load(PC + p + '.yaml'))
        assert a.pop('_BASE_CONFIG_') == PC + p + '.yaml', new   # the parent's own pointer, bookkeeping only
        b.pop('_BASE_CONFIG_')
        assert budget(load(PC + p + '.yaml').DATA_CONFIG) == {'train': old_budget, 'test': old_budget}, new
        assert budget(load(A156 + new + '.yaml').DATA_CONFIG) == {'train': common, 'test': common}, new
        b2 = copy.deepcopy(b)
        for step in b2['DATA_CONFIG']['DATA_PROCESSOR']:
            if step['NAME'] == 'sample_points':
                step['NUM_POINTS'] = {'train': common, 'test': common}
        assert a == b2, new                      # everything else, every block, identical
        assert a != b, new


def test_budget_equals_the_controls_and_the_rest_of_the_processor_is_the_rows():
    for new, (p, _, l, common) in ROWS.items():
        a, ctl, row = load(A156 + new + '.yaml'), load(A112 + l + '.yaml'), load(PC + p + '.yaml')
        assert budget(a.DATA_CONFIG) == budget(ctl.DATA_CONFIG) == {'train': common, 'test': common}, new
        names = [s.NAME for s in a.DATA_CONFIG.DATA_PROCESSOR]
        assert names == [s.NAME for s in row.DATA_CONFIG.DATA_PROCESSOR], new
        assert names == ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']


def test_model_optimization_and_eval_block_equal_the_row_and_the_control():
    for new, (p, _, l, _) in ROWS.items():
        a, row, ctl = load(A156 + new + '.yaml'), load(PC + p + '.yaml'), load(A112 + l + '.yaml')
        assert plain(a.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == X1_NPOINT, new
        for key in ('MODEL', 'OPTIMIZATION', 'DATA_CONFIG_TAR', 'CLASS_NAMES'):
            assert plain(a[key]) == plain(row[key]) == plain(ctl[key]), (new, key)
        assert budget(a.DATA_CONFIG_TAR) == {'train': 28672, 'test': 28672}, new


def test_controls_calibration_does_not_read_the_reference_rows_budget():
    for new, (p, _, l, _) in ROWS.items():
        ctl = load(A112 + l + '.yaml')
        assert ctl.DATA_CONFIG.HIST_DIST_REFERENCE_CFG == PC + p + '.yaml', new
        assert ctl.DATA_CONFIG.get('HIST_DIST_BEFORE_POINT_BUDGET', False) is True, new


def test_item194d_differs_from_the_scan_pattern_row_in_the_beam_draw_only():
    strip = lambda d: {k: strip(v) if isinstance(v, dict) else v for k, v in d.items() if k != '_BASE_CONFIG_'}   # noqa: E731
    new = strip(plain(load('cfgs/da-ieee-access-analysis/item194/iassd-item194-w2n-randomrows.yaml')))
    assert new['DATA_CONFIG']['RING_PATTERN'].pop('ROW_DRAW') == 'random'
    assert new == strip(plain(load(A156 + 'iassd-ringpattern-pb20480-waymo2nuscenes.yaml')))
