"""Item 123 (experiments_md 20261003_05 §5 item 123): the 15 / 10-sweep rows repeated at the rule's depths, Boston 22 /
Singapore 17. Every new config differs from the file of the run it repeats in the depths alone (plus, for the IA-SSD PB
children, the rule PB budgets their own census gives), checked on the RESOLVED configs.

- IA-SSD census parent vs A2R's file: MAX_SWEEPS of the two source blocks only.
- LN detector vs item 93's T_acc file (38154): MAX_SWEEPS of the two source blocks only; LayerNorm kept.
- Its Waymo twin vs the detector: the same MODEL, OPTIMIZATION and source blocks (block order aside); its DATA_CONFIG_TAR is
  the one item 93's Waymo twin scored T_acc with.
- The IA-SSD PB children (written from the census): MAX_SWEEPS and, in the source blocks' voxel step, NUM_POINTS and
  MAX_NUMBER_OF_VOXELS only, against A2's PB configs (30427 / 30515 and their crop twin).
"""
import sys
from pathlib import Path

import pytest
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402

P = 'cfgs/da-ieee-access-pointrcnn/'
I93 = 'cfgs/da-ieee-access-analysis/item93/'
I123 = 'cfgs/da-ieee-access-analysis/item123/'
DEPTHS = {('DATA_CONFIGS', 'NUSCENES_N008', 'MAX_SWEEPS'): (15, 22),
          ('DATA_CONFIGS', 'NUSCENES_N015', 'MAX_SWEEPS'): (10, 17)}


def load(path, monkeypatch):
    monkeypatch.chdir(TOOLS)
    return cfg_from_yaml_file(path, EasyDict())


def flat(x, pre=()):
    """Leaves of a resolved config, keyed by path; list items keyed by index. Bookkeeping keys are dropped."""
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ('_BASE_CONFIG_', 'BASE_CONFIG_PATH'):
                continue
            out.update(flat(v, pre + (k,)))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            out.update(flat(v, pre + (i,)))
    else:
        out[pre] = x
    return out


def diff(a, b):
    fa, fb = flat(a), flat(b)
    return {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}


def test_flat_diff_sees_a_changed_leaf_and_a_dropped_one():
    a = {'A': {'B': [1, {'C': 2}]}, '_BASE_CONFIG_': 'x'}
    b = {'A': {'B': [1, {'C': 3}]}, '_BASE_CONFIG_': 'y', 'D': 4}
    assert diff(a, b) == {('A', 'B', 1, 'C'): (2, 3), ('D',): (None, 4)}


def test_iassd_census_parent_differs_from_a2r_in_the_depths_only(monkeypatch):
    old = load(P + 'iassd-accum-legaldepth-recount-nuscenes2kitti.yaml', monkeypatch)
    new = load(P + 'iassd-accum-procdepth-recount-nuscenes2kitti.yaml', monkeypatch)
    assert diff(old, new) == DEPTHS


def test_ln_detector_differs_from_t_acc_in_the_depths_only(monkeypatch):
    old = load(I93 + 'centerpoint-item93-t-accum-nuscenes2kitti.yaml', monkeypatch)
    new = load(I123 + 'centerpoint-item123-t-accum-procdepth-nuscenes2kitti.yaml', monkeypatch)
    assert diff(old, new) == DEPTHS
    assert new.MODEL.NORM_SWAP.TYPE == 'layer'
    assert list(new.DATA_CONFIGS.keys()) == list(old.DATA_CONFIGS.keys()) == ['NUSCENES_N015', 'NUSCENES_N008']
    assert new.OPTIMIZATION.NUM_EPOCHS == 20


def test_ln_waymo_twin_scores_the_same_model_with_item93s_waymo_target(monkeypatch):
    det = load(I123 + 'centerpoint-item123-t-accum-procdepth-nuscenes2kitti.yaml', monkeypatch)
    twin = load(I123 + 'centerpoint-item123-t-accum-procdepth-nuscenes2waymo.yaml', monkeypatch)
    old_twin = load(I93 + 'centerpoint-item93-t-accum-nuscenes2waymo.yaml', monkeypatch)
    for key in ('MODEL', 'OPTIMIZATION', 'CLASS_NAMES'):
        assert diff(det[key], twin[key]) == {}, key
    assert set(det.DATA_CONFIGS) == set(twin.DATA_CONFIGS)
    for blk in det.DATA_CONFIGS:
        assert diff(det.DATA_CONFIGS[blk], twin.DATA_CONFIGS[blk]) == {}, blk
    assert diff(twin.DATA_CONFIG_TAR, old_twin.DATA_CONFIG_TAR) == {}
    assert twin.DATA_CONFIG_TAR.DATASET == 'WaymoDataset'


# The PB children exist once the census has run and make_iassd_pb_configs.py has written them (rows A2pd / A2pd_crop).
PB = [('iassd-accum-legaldepth-recount-pb-nuscenes2kitti', 'iassd-accum-procdepth-recount-pb-nuscenes2kitti'),
      ('iassd-accum-legaldepth-recount-pb-nuscenes2kitti-fovtar', 'iassd-accum-procdepth-recount-pb-nuscenes2kitti-fovtar')]


@pytest.mark.parametrize('old_stem,new_stem', PB)
def test_iassd_pb_children_differ_in_depths_budgets_and_cap_only(old_stem, new_stem, monkeypatch):
    if not (TOOLS / (P + new_stem + '.yaml')).exists():
        pytest.skip('written after the census')
    old = load(P + old_stem + '.yaml', monkeypatch)
    new = load(P + new_stem + '.yaml', monkeypatch)
    d = diff(old, new)
    allowed = set(DEPTHS)
    for blk in ('NUSCENES_N008', 'NUSCENES_N015'):
        procs = new.DATA_CONFIGS[blk].DATA_PROCESSOR
        i = [p.NAME for p in procs].index('sample_points_by_voxels')
        for key in ('NUM_POINTS', 'MAX_NUMBER_OF_VOXELS'):
            for mode in ('train', 'test'):
                allowed.add(('DATA_CONFIGS', blk, 'DATA_PROCESSOR', i, key, mode))
        assert procs[i].NUM_POINTS.train == procs[i].NUM_POINTS.test
        assert procs[i].NUM_POINTS.train <= procs[i].MAX_NUMBER_OF_VOXELS.train
        assert procs[i].NUM_POINTS.train % 4096 == 0
    assert set(d) <= allowed, sorted(set(d) - allowed)
    assert all(d[k] == v for k, v in DEPTHS.items())


# ------------------------------------------------------------------ the generator's item 123 rows (make_iassd_pb_configs.py)
sys.path.insert(0, str(TOOLS / 'analysis'))
import make_iassd_pb_configs as M  # noqa: E402


def test_voxel_cap_rule():
    assert M.voxel_cap('A2pd', 139765) == 150000        # A2's census maximum at 15 / 10
    assert M.voxel_cap('A2pd', 150000) == 150000
    assert M.voxel_cap('A2pd', 150001) == 151552        # 37 x 4,096
    assert M.voxel_cap('A2pd_crop', 160000) == 163840   # 40 x 4,096
    with pytest.raises(AssertionError):                 # A2's own rows keep the fixed cap and its assertion
        M.voxel_cap('A2', 150001)
    assert M.pb_budget(126976) == 126976 and M.pb_budget(126977) == 131072


def fake_census(d, occupied_max, p99_budget):
    import json
    for blk in ('NUSCENES_N008', 'NUSCENES_N015'):
        res = {'split': 'train', 'pb_value': True, 'dataset_len': 15695,
               'summary': {'frames': 1000, 'pb_budget': 999999,
                           'voxel_step': {'voxel': [0.1, 0.1, 0.15], 'occupied_max': occupied_max,
                                          'pb_budget_on_voxel_output': p99_budget}}}
        (d / ('iassd-accum-procdepth-recount-nuscenes2kitti__%s__train.json' % blk)).write_text(json.dumps(res))


@pytest.mark.parametrize('occ_max,want_cap', [(149000, 150000), (160000, 163840)])
def test_a2pd_rows_take_source_budgets_from_the_new_census_and_the_target_from_a2s(occ_max, want_cap, tmp_path,
                                                                                    monkeypatch):
    import yaml
    fake_census(tmp_path, occ_max, 143360)
    monkeypatch.chdir(TOOLS)
    loader = lambda p: cfg_from_yaml_file(p, EasyDict())  # noqa: E731
    for row, tar in (('A2pd', 131072), ('A2pd_crop', 20480)):
        stem, text, budgets = M.render(row, str(tmp_path), loader)
        assert budgets == {'NUSCENES_N008': 143360, 'NUSCENES_N015': 143360, 'DATA_CONFIG_TAR': tar}
        doc = yaml.safe_load(text)
        for blk in ('NUSCENES_N008', 'NUSCENES_N015'):
            step = [p for p in doc['DATA_CONFIGS'][blk]['DATA_PROCESSOR'] if p['NAME'] == 'sample_points_by_voxels']
            assert len(step) == 1
            assert step[0]['MAX_NUMBER_OF_VOXELS'] == {'train': want_cap, 'test': want_cap}
            assert step[0]['NUM_POINTS'] == {'train': 143360, 'test': 143360}
        assert ('Voxel cap (item 123' in text) and ('NUSCENES_N008 %d' % want_cap in text)
        assert M.CENSUS_A2 in text and str(tmp_path) in text
