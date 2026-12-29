"""T05 §5 item 142 (design fixed in experiments_md a5b738d, 2026-12-21 08:45 JST).

Part A: each lattice + density config (L+D) differs from its lattice row as trained (L) only in the five HIST keys and
the two processor entries (sample_points_hist_based, then drop_empty_gt_boxes) inserted after shuffle_points.
Part B: the thinned-Waymo eval twin differs from the control's Waymo eval config only in DATA_CONFIG_TAR.RING_PATTERN,
which equals 31713's twin's.
"""
import copy
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
import _init_path  # noqa: F401,E402

D = 'cfgs/da-ieee-access-analysis/item142/'
PAIRS = [  # (L+D config, L config, DATA_CONFIGS entry or None)
    (D + 'centerpoint-item142-w2n-latden.yaml', 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml', None),
    (D + 'centerpoint-item142-p2n-latden.yaml', 'cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml', None),
    (D + 'centerpoint-item142-l40-latden.yaml', 'cfgs/da-ieee-access/centerpoint-ringpattern-lyft40-lyft2nuscenes.yaml',
     'LYFT_40BEAM'),
    (D + 'centerpoint-item142-l64-latden.yaml',
     'cfgs/da-ieee-access-analysis/item137/centerpoint-item137-pl64-on-nuscenes-ruleg.yaml', None),
]
HIST = {'HIST_DIST_ON_THE_FLY': True, 'HIST_DIST_IN_GRID': True, 'HIST_DIST_FRAMES': 1000, 'HIST_DIST_BINS': 50,
        'HIST_DIST_MAX_DIST': 75.0}
WAYMO_TWIN = D + 'centerpoint-item142-control-on-waymo-patternhdl32e.yaml'
WAYMO_BASE = 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml'
WAYMO_31713 = 'cfgs/da-ieee-access-analysis/sensitivity/centerpoint-sourceonly-waymo2waymo-patternhdl32e.yaml'


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(cwd)


def plain(x):
    """EasyDict / list tree -> plain dict / list, so == compares values only. `_BASE_CONFIG_` keys are dropped at every
    level: they record a parent's own path (a nested one survives only where that block was not overridden), not a
    setting."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def block_of(cfg, entry):
    return cfg.DATA_CONFIGS[entry] if entry else cfg.DATA_CONFIG


@pytest.mark.parametrize('new,old,entry', PAIRS)
def test_latden_adds_only_the_drop(new, old, entry):
    a, b = plain(load(new)), plain(load(old))
    ba = a['DATA_CONFIGS'][entry] if entry else a['DATA_CONFIG']
    bb = b['DATA_CONFIGS'][entry] if entry else b['DATA_CONFIG']
    for k, v in HIST.items():
        assert ba.pop(k) == v
        assert k not in bb
    pa, pb = ba.pop('DATA_PROCESSOR'), bb.pop('DATA_PROCESSOR')
    names = [p['NAME'] for p in pa]
    assert [p['NAME'] for p in pb] == ['mask_points_and_boxes_outside_range', 'shuffle_points', 'transform_points_to_voxels']
    assert names == ['mask_points_and_boxes_outside_range', 'shuffle_points', 'sample_points_hist_based',
                     'drop_empty_gt_boxes', 'transform_points_to_voxels']
    assert pa[2] == {'NAME': 'sample_points_hist_based', 'MIN_HIST_BIN_FRACTION': 0.01}
    assert pa[3] == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}
    assert [pa[0], pa[1], pa[4]] == pb
    assert a == b


@pytest.mark.parametrize('new,old,entry', PAIRS)
def test_lattice_step_present(new, old, entry):
    rp = block_of(load(new), entry).RING_PATTERN
    assert rp.SPACING_DEG == 1.33 and rp.AZ_RES_DEG == 0.332


def test_waymo_twin_adds_only_the_eval_cut():
    a, b = plain(load(WAYMO_TWIN)), plain(load(WAYMO_BASE))
    ref = plain(load(WAYMO_31713))['DATA_CONFIG_TAR']['RING_PATTERN']
    rp = a['DATA_CONFIG_TAR'].pop('RING_PATTERN')
    assert 'RING_PATTERN' not in b['DATA_CONFIG_TAR']
    assert rp == ref
    assert rp['APPLY_AT_EVAL'] is True and rp['TOP_ONLY'] is True
    assert a == b
