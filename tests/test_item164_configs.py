"""Item 164 (experiments_md T05 §5 item 164): IA-SSD's scan-pattern run P and its equal-density control L on Lyft-64, item 98's
x4 network. On the RESOLVED configs: each row is the x4 Lyft-64 oracle (38490) plus exactly the keys CenterPoint's P / L (item
121) add to CenterPoint's Lyft-64 oracle, with the same values, except what a fixed point budget changes (the processor, L's
reference and HIST_DIST_BEFORE_POINT_BUDGET); and P and L train at ONE budget."""
import os
import sys
from pathlib import Path

from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/'
O = A + 'item98/iassd-x4-oracle-pb-lyft64.yaml'
P = A + 'item164/iassd-x4-ringpattern-pb-lyft64.yaml'
L = A + 'item164/iassd-x4-latcount-pb-lyft64.yaml'
CO = A + 'factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml'
CP = A + 'factorswap-lyft64/centerpoint-factorswap-lyft64-p-ringpattern.yaml'
CL = A + 'factorswap-lyft64/centerpoint-factorswap-lyft64-l-latcount.yaml'
STEPS = ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']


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


def added(row, base):
    """The training block's keys a row adds to its base, with values; the rest of the block must be the base's. The block's
    own _BASE_CONFIG_ pointer (no runtime reader) is resolved away in a child, so it is left out."""
    r, b = ({k: v for k, v in c['DATA_CONFIG'].items() if k != '_BASE_CONFIG_'} for c in (row, base))
    assert not set(b) - set(r), set(b) - set(r)
    changed = {k for k in b if r[k] != b[k]}
    assert changed <= {'DATA_PROCESSOR'}, changed
    return {k: v for k, v in r.items() if k not in b}


def step(cfg, name):
    s = [x for x in cfg['DATA_CONFIG']['DATA_PROCESSOR'] if x['NAME'] == name]
    assert len(s) == 1, name
    return s[0]


def test_everything_outside_the_training_block_is_the_oracles():
    o = load(O)
    for row in (P, L):
        r = load(row)
        assert {k: v for k, v in r.items() if k != 'DATA_CONFIG'} == {k: v for k, v in o.items() if k != 'DATA_CONFIG'}, row
        assert r['DATA_CONFIG']['LIDAR_CONFIG'] == 64 and r['DATA_CONFIG']['SHIFT_COOR'] == [0.0, 0.0, 2.04]


def test_p_adds_centerpoints_p_keys():
    assert added(load(P), load(O)) == added(load(CP), load(CO))
    assert set(added(load(P), load(O))) == {'KEEP_FRAMES', 'RING_PATTERN'}


def test_l_adds_centerpoints_l_keys_with_its_own_reference_before_the_budget():
    got, want = added(load(L), load(O)), added(load(CL), load(CO))
    assert got.pop('HIST_DIST_BEFORE_POINT_BUDGET') is True
    assert got.pop('HIST_DIST_REFERENCE_CFG') == P and want.pop('HIST_DIST_REFERENCE_CFG') == CP
    assert got == want
    # L's reference is CenterPoint's reference but for the processor
    a, b = load(P)['DATA_CONFIG'], load(CP)['DATA_CONFIG']
    assert {k: v for k, v in a.items() if k != 'DATA_PROCESSOR'} == {k: v for k, v in b.items() if k != 'DATA_PROCESSOR'}


def test_processors_and_one_budget():
    p, l, o = load(P), load(L), load(O)
    assert [s['NAME'] for s in p['DATA_CONFIG']['DATA_PROCESSOR']] == STEPS
    assert [s['NAME'] for s in l['DATA_CONFIG']['DATA_PROCESSOR']] == STEPS[:1] + ['sample_points_hist_based'] + STEPS[1:]
    for name in (STEPS[0], STEPS[2], STEPS[3]):
        assert step(p, name) == step(l, name) == step(o, name), name
    assert step(l, 'sample_points_hist_based') == step(load(CL), 'sample_points_hist_based')
    b = step(p, 'sample_points')['NUM_POINTS']
    assert b == step(l, 'sample_points')['NUM_POINTS'] and b['train'] == b['test'] and b['train'] % 4096 == 0


def test_the_budget_is_set_before_a_launch():
    for row in (P, L):
        assert 'BUDGET PENDING' not in (TOOLS / row).read_text(), row
