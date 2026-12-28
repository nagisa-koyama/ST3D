"""Item 170 (experiments_md T05 §5 item 170): P_s->N's source-only IA-SSD detector at rule PB's budgets.

It must be the pair's scan-pattern row (item 156, 42813 / 42814) without RING_PATTERN and at the source's own census budget;
its training block must be the one the census measured (item 98's Pandar64 oracle, CPU job 38485); MODEL, OPTIMIZATION and the
nuScenes eval block must equal both rows it is read against. It must relate to them as the W->N twin relates to its rows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_item156_configs import A112, A156, PC, X1_NPOINT, budget, load, plain  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item170_check as K  # noqa: E402

NEW = K.CFG
P = A156 + 'iassd-ringpattern-pb24576-pandaset2nuscenes.yaml'
L = A112 + 'iassd-latcount-pb-pandaset2nuscenes.yaml'
ORACLE = 'cfgs/da-ieee-access-analysis/item98/iassd-x4-oracle-pb-pandar64.yaml'
W_SO, W_P = PC + 'iassd-sourceonly-pb-waymo2nuscenes.yaml', A156 + 'iassd-ringpattern-pb20480-waymo2nuscenes.yaml'


def bare(rel):
    """The resolved config without its files' pointers (`_BASE_CONFIG_`, also inside the two data blocks): bookkeeping only."""
    c = plain(load(rel))
    for d in (c, c['DATA_CONFIG'], c['DATA_CONFIG_TAR']):
        d.pop('_BASE_CONFIG_', None)
    return c


def with_budget(block, n):
    block = plain(block)
    for step in block['DATA_PROCESSOR']:
        if step['NAME'] == 'sample_points':
            step['NUM_POINTS'] = {'train': n, 'test': n}
    return block


def test_only_the_downsampling_and_the_budget_differ_from_the_scan_pattern_row():
    a, b = bare(NEW), bare(P)
    assert b['DATA_CONFIG'].pop('RING_PATTERN')
    b['DATA_CONFIG'] = with_budget(b['DATA_CONFIG'], 114688)
    assert a == b


def test_no_downsampling_of_any_kind():
    dc = load(NEW).DATA_CONFIG
    for key in ('RING_PATTERN', 'RING_FOV_CUT', 'HIST_DIST_ON_THE_FLY', 'HIST_DIST_REFERENCE_CFG'):
        assert key not in dc, key
    assert [s.NAME for s in dc.DATA_PROCESSOR] == ['mask_points_and_boxes_outside_range', 'sample_points',
                                                   'drop_empty_gt_boxes', 'shuffle_points']


def test_training_block_is_the_one_the_census_measured():
    a, o = bare(NEW)['DATA_CONFIG'], bare(ORACLE)['DATA_CONFIG']
    assert o.pop('MAX_SWEEPS') == 1 and a.get('MAX_SWEEPS', 1) == 1     # one frame in both
    assert a == o and budget(load(NEW).DATA_CONFIG) == {'train': 114688, 'test': 114688}


def test_model_optimization_and_eval_block_equal_both_rows():
    a, p, l = bare(NEW), bare(P), bare(L)
    assert a['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'] == X1_NPOINT
    for key in ('MODEL', 'OPTIMIZATION', 'DATA_CONFIG_TAR', 'CLASS_NAMES', 'ONTOLOGY'):
        assert a[key] == p[key] == l[key], key
    assert a['OPTIMIZATION']['NUM_EPOCHS'] == 115 and budget(load(NEW).DATA_CONFIG_TAR) == {'train': 28672, 'test': 28672}


def test_it_relates_to_its_scan_pattern_row_as_the_waymo_twin_does():
    ws, wp = bare(W_SO), bare(W_P)
    assert wp['DATA_CONFIG'].pop('RING_PATTERN') and 'RING_PATTERN' not in ws['DATA_CONFIG']
    wp['DATA_CONFIG'] = with_budget(wp['DATA_CONFIG'], 180224)
    assert ws == wp


# --- the check that runs before submission and after the start
DP = "cfg.DATA_CONFIG.DATA_PROCESSOR: [{'NAME': 'sample_points', 'NUM_POINTS': {'train': %d, 'test': %d}}]"
RINGS = ['cfg.DATA_CONFIG.RING_PATTERN = edict()'] + ['cfg.DATA_CONFIG.RING_PATTERN.%s: x' % k for k in 'ABCD']
TWIN = ['cfg._BASE_CONFIG_: a.yaml', *RINGS, DP % (24576, 24576), 'cfg.MODEL.X: 1', 'cfg.TAG: old']
ROW = [DP % (114688, 114688), 'cfg.MODEL.X: 1', 'cfg.TAG: new']


def test_check_passes_the_declared_change_and_nothing_else():
    assert K.pre_problems(ROW, TWIN) == ([], [])
    assert K.pre_problems([K.BLOCK_POINTERS[0]] + ROW, TWIN) == ([], [])
    assert K.pre_problems([K.BLOCK_POINTERS[0].replace('pandaset', 'waymo')] + ROW, TWIN)[0]    # another dataset file
    assert K.pre_problems(ROW + RINGS[1:2], TWIN)[0]                    # a downsampling key left in the new row
    assert K.pre_problems([DP % (24576, 24576)] + ROW[1:], TWIN)[0]     # the budget not raised
    assert K.pre_problems([ROW[0], 'cfg.MODEL.X: 2', ROW[2]], TWIN) == (['cfg.MODEL.X: 2'], ['cfg.MODEL.X: 1'])


def test_check_refuses_a_twin_without_the_scan_pattern():
    try:
        K.pre_problems(ROW, ROW)
    except AssertionError:
        return
    raise AssertionError('a twin without RING_PATTERN lines must be refused')


def test_post_lists_another_number_of_loader_processes_and_still_fails_other_arguments():
    def log(cfg, **extra):
        return dict(args={'seed': '666', 'fix_random_seed': 'True', 'epochs': '115', 'workers': '8', **extra}, cfg=cfg, cal=[], batch='6')
    assert K.post_problems(log(ROW), log(TWIN), 666) == ([], [])
    assert K.post_problems(log(ROW, workers='14'), log(TWIN), 666) == ([], ['workers 14 (twin 8)'])
    assert K.post_problems(log(ROW, workers='14', epochs='7'), log(TWIN), 666)[0]
