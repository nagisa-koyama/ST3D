"""Item 112 (experiments_md T05 §5 item 112): the x1 IA-SSD equal-density controls of V-E on W->N and P_s->N.

Each config must be item 98's x4 L config for the same source WITHOUT the x4 NPOINT_LIST (so its data path is the one
38486 / 38611 already ran), and its MODEL / OPTIMIZATION / target block must be the x1 rule-PB lattice row's (30413 / 30445),
the row it is read against. Against its rule-PB C1 parent it may differ only in the two HIST_DIST keys and the budget.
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
A98 = 'cfgs/da-ieee-access-analysis/item98/'
A112 = 'cfgs/da-ieee-access-analysis/item112/'
# new x1 L -> (item 98's x4 L, rule PB x1 lattice row P, rule PB x1 C1 parent, budget)
ROWS = {
    'iassd-latcount-pb-waymo2nuscenes': ('iassd-x4-latcount-pb-waymo2nuscenes', 'iassd-ringpattern-pb-waymo2nuscenes',
                                         'iassd-global-toponly-recount-pb-waymo2nuscenes', 20480),
    'iassd-latcount-pb-pandaset2nuscenes': ('iassd-x4-latcount-pb-pandaset2nuscenes', 'iassd-ringpattern-pb-pandaset2nuscenes',
                                            'iassd-global-fovcut-recount-pb-pandaset2nuscenes', 24576),
}
X1_NPOINT = [[4096], [1024], [512], [256], [-1], [256]]
X4_NPOINT = [[16384], [4096], [2048], [1024], [-1], [1024]]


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


def without(d, keys):
    d = copy.deepcopy(plain(d))
    for k in keys:
        d.pop(k, None)
    return d


def test_equals_item98_x4_L_but_for_the_x4_npoint_list():
    for new, (x4, _, _, _) in ROWS.items():
        a, b = plain(load(A112 + new + '.yaml')), plain(load(A98 + x4 + '.yaml'))
        assert b['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] == X4_NPOINT
        assert a['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] != X4_NPOINT
        b['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] = a['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST']
        assert a['DATA_CONFIG'] == b['DATA_CONFIG'], new
        if 'waymo' in new:      # the Waymo x4 L changes only NPOINT_LIST beyond the data block
            assert a == b, new


def test_model_optimization_and_target_block_are_the_x1_lattice_rows():
    for new, (_, p, c1, _) in ROWS.items():
        a, lp, lc = load(A112 + new + '.yaml'), load(PC + p + '.yaml'), load(PC + c1 + '.yaml')
        for key in ('MODEL', 'OPTIMIZATION', 'DATA_CONFIG_TAR', 'CLASS_NAMES'):
            assert plain(a[key]) == plain(lp[key]), (new, key)
            assert plain(a[key]) == plain(lc[key]), (new, key)
        assert plain(a.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST) == X1_NPOINT


def test_differs_from_its_C1_parent_only_in_the_L_keys_and_the_budget():
    for new, (_, p, c1, bud) in ROWS.items():
        a, lc = load(A112 + new + '.yaml'), load(PC + c1 + '.yaml')
        assert a.DATA_CONFIG.HIST_DIST_REFERENCE_CFG == PC + p + '.yaml'
        assert a.DATA_CONFIG.HIST_DIST_IN_GRID is True
        assert lc.DATA_CONFIG.get('HIST_DIST_REFERENCE_CFG') != a.DATA_CONFIG.HIST_DIST_REFERENCE_CFG
        assert budget(a.DATA_CONFIG) == {'train': bud, 'test': bud}
        assert a.DATA_CONFIG.HIST_DIST_BEFORE_POINT_BUDGET is True
        procs_a = [q.NAME for q in a.DATA_CONFIG.DATA_PROCESSOR]
        procs_c = [q.NAME for q in lc.DATA_CONFIG.DATA_PROCESSOR]
        assert procs_a == procs_c
        da = without(a.DATA_CONFIG, ['HIST_DIST_REFERENCE_CFG', 'HIST_DIST_IN_GRID', 'DATA_PROCESSOR'])
        dc = without(lc.DATA_CONFIG, ['HIST_DIST_REFERENCE_CFG', 'HIST_DIST_IN_GRID', 'DATA_PROCESSOR'])
        assert da == dc, new
        pa = [without(q, ['NUM_POINTS']) for q in a.DATA_CONFIG.DATA_PROCESSOR]
        pc = [without(q, ['NUM_POINTS']) for q in lc.DATA_CONFIG.DATA_PROCESSOR]
        assert pa == pc, new
