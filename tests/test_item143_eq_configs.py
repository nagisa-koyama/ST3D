"""T05 §5 item 143, analysis 2: the equal-count control for accumulation (EQ).

- EQ differs from ACC's training config (29354 / 38469) only in, per platform, the five HIST keys, the two reference keys
  (the 1-sweep reference, the same platform's block) and the two processor entries inserted after shuffle_points.
- The reference differs from ACC's training config only in MAX_SWEEPS 1 on both platforms.
- The identity config differs from EQ only in the reference, which is ACC's own training config.
- ACC's two scoring configs share EQ's model and classes, so EQ's checkpoints score through them.
- The pure helpers of analysis/item143_eq_checks.py.
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import item143_eq_checks as chk  # noqa: E402

D = 'cfgs/da-ieee-access-analysis/item143/'
EQ = D + 'centerpoint-item143-eq-nuscenes2waymo.yaml'
REF = D + 'centerpoint-item143-acc-1sweep-reference.yaml'
IDN = D + 'centerpoint-item143-eq-identity-nuscenes2waymo.yaml'
ACC = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2waymo.yaml'
SCORE_K = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml'
SCORE_W = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml'
BLOCKS = ['NUSCENES_N008', 'NUSCENES_N015']
HIST = {'HIST_DIST_ON_THE_FLY': True, 'HIST_DIST_IN_GRID': True, 'HIST_DIST_FRAMES': 1000, 'HIST_DIST_BINS': 50,
        'HIST_DIST_MAX_DIST': 75.0}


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
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def test_eq_adds_only_the_count_match():
    a, b = plain(load(EQ)), plain(load(ACC))
    assert list(a['DATA_CONFIGS']) == list(b['DATA_CONFIGS']) == BLOCKS
    for blk in BLOCKS:
        ba, bb = a['DATA_CONFIGS'][blk], b['DATA_CONFIGS'][blk]
        for k, v in HIST.items():
            assert ba.pop(k) == v and k not in bb
        assert ba.pop('HIST_DIST_REFERENCE_CFG') == REF
        assert ba.pop('HIST_DIST_REFERENCE_BLOCK') == blk
        pa, pb = ba.pop('DATA_PROCESSOR'), bb.pop('DATA_PROCESSOR')
        assert [p['NAME'] for p in pb] == ['mask_points_and_boxes_outside_range', 'shuffle_points',
                                           'transform_points_to_voxels']
        assert [p['NAME'] for p in pa] == ['mask_points_and_boxes_outside_range', 'shuffle_points',
                                           'sample_points_hist_based', 'drop_empty_gt_boxes', 'transform_points_to_voxels']
        assert pa[2] == {'NAME': 'sample_points_hist_based', 'MIN_HIST_BIN_FRACTION': 0.0}   # every populated bin thinned
        assert pa[3] == {'NAME': 'drop_empty_gt_boxes', 'MIN_POINTS': 1}
        assert [pa[0], pa[1], pa[4]] == pb
    assert a == b


def test_eq_keeps_acc_depths_and_compensation():
    c = load(EQ)
    assert c.DATA_CONFIGS.NUSCENES_N008.MAX_SWEEPS == 22 and c.DATA_CONFIGS.NUSCENES_N015.MAX_SWEEPS == 17
    for blk in BLOCKS:
        assert c.DATA_CONFIGS[blk].GT_BOXES_MOTION_COMPENSATION is True
        assert c.DATA_CONFIGS[blk].VEHICLE == {'NUSCENES_N008': 'n008', 'NUSCENES_N015': 'n015'}[blk]
    assert c.OPTIMIZATION.NUM_EPOCHS == 20 and c.OPTIMIZATION.BATCH_SIZE_PER_GPU == 3


def test_reference_is_acc_at_one_sweep():
    a, b = plain(load(REF)), plain(load(ACC))
    for blk in BLOCKS:
        assert a['DATA_CONFIGS'][blk].pop('MAX_SWEEPS') == 1
        b['DATA_CONFIGS'][blk].pop('MAX_SWEEPS')
    assert a == b


def test_identity_differs_only_in_the_reference():
    a, b = plain(load(IDN)), plain(load(EQ))
    for blk in BLOCKS:
        assert a['DATA_CONFIGS'][blk].pop('HIST_DIST_REFERENCE_CFG') == ACC
        assert b['DATA_CONFIGS'][blk].pop('HIST_DIST_REFERENCE_CFG') == REF
    assert a == b


@pytest.mark.parametrize('score', [SCORE_K, SCORE_W])
def test_acc_scoring_configs_fit_eq_checkpoints(score):
    a, b = plain(load(EQ)), plain(load(score))
    assert a['MODEL'] == b['MODEL'] and a['CLASS_NAMES'] == b['CLASS_NAMES'] and a['ONTOLOGY'] == b['ONTOLOGY']


def test_arrays_equal():
    a = np.array([1.0, np.nan], dtype=np.float32)
    assert chk.arrays_equal(a, a.copy())
    assert not chk.arrays_equal(a, a.astype(np.float64))
    assert not chk.arrays_equal(np.zeros((2, 3)), np.zeros((3, 2)))
    assert chk.arrays_equal(np.arange(3), np.arange(3)) and not chk.arrays_equal(np.arange(3), np.array([0, 1, 3]))


def test_compare_samples():
    d1 = {'points': np.ones((3, 3), np.float32), 'gt_boxes': np.zeros((1, 8)), 'frame_id': 'a'}
    assert chk.compare_samples(d1, dict(d1)) == []
    d2 = dict(d1, points=np.ones((2, 3), np.float32), frame_id='b')
    assert chk.compare_samples(d1, d2) == ['frame_id', 'points']
    d3 = {k: v for k, v in d1.items() if k != 'gt_boxes'}
    assert chk.compare_samples(d1, d3) == ['gt_boxes']


def test_calibration_check():
    src = np.array([0.0, 100, 100, 100, 100])
    tgt = np.array([0.0, 5, 5, 5, 5])
    r = chk.calibration_check(src, tgt, np.array([1.0, 0.05, 0.05, 0.05, 0.05]))   # bin 0 empty on both sides
    assert r['passed'] and r['populated'] == 4
    r = chk.calibration_check(src, tgt, np.array([1.0, 0.05, 1.0, 0.05, 0.05]))
    assert not r['passed'] and r['populated_at_or_above_1'] == [2]
    assert not chk.calibration_check(np.zeros(3), np.zeros(3), np.ones(3))['passed']


def test_calibration_check_catches_a_guarded_source_bin():
    """CPU job 41628 (Singapore, MIN_HIST_BIN_FRACTION 0.01) passed the old check while the 0-1.5-m bin stayed whole: the single
    sweep holds 0.58 points per frame there (under 1 % of its mean bin) and the accumulated cloud 2,988; the gate 41631 then
    read 1.46 x S's points at 0-5 m. Its first bins, in points per frame."""
    src = np.array([2987.6, 16451.7, 56553.2, 59691.0] + [8066.0] * 46)
    tgt = np.array([0.58, 678.82, 4233.53, 4135.40] + [471.3] * 46)
    rate = np.array([1.0, 0.0413, 0.0749, 0.0693] + [0.058] * 46)
    r = chk.calibration_check(src, tgt, rate)
    assert not r['passed'] and r['populated_at_or_above_1'] == [0]
    assert r['source_share_kept_whole'] == pytest.approx(src[0] / src.sum())


def test_gate_reading():
    edges = list(np.arange(0.0, 80.0, 5.0))   # 15 bins; 0-70 m = 14
    ref = np.full(15, 100.0)
    r = chk.gate_reading(ref * 1.05, ref, edges)
    assert r['passed'] and len(r['ratio']) == 14 and abs(r['frame_ratio'] - 1.05) < 1e-9
    eq = ref.copy(); eq[3] = 89.0
    assert chk.gate_reading(eq, ref, edges)['bins_outside'] == [3]
    eq = ref.copy(); eq[14] = 500.0              # 70-75 m is outside the gate
    assert chk.gate_reading(eq, ref, edges)['passed']
    ref2 = ref.copy(); ref2[0] = 1.0; eq = ref2.copy(); eq[0] = 3.0   # a bin under 1 % of the reference is not read
    assert chk.gate_reading(eq, ref2, edges)['passed']


def _measure(path, block, mean, calibrated, ref_block):
    import json
    edges = list(np.arange(0.0, 80.0, 5.0))
    src = {u: {'frames': 4, 'mean': list(mean)} for u in ('points', 'points_all', 'voxels')}
    src['boxes_per_frame'] = {'Car': 9.0}
    src['car_points_median'] = 30.0
    with open(path, 'w') as f:
        json.dump(dict(cfg='x', block=block, calibrated=calibrated, in_grid=calibrated, reference_block=ref_block,
                       edges=edges, source=src), f)


def test_gate_end_to_end(tmp_path):
    """gate() on two measure files: the debug run 41619 died in gate's summary print (seven values for six fields)."""
    ref = np.full(15, 100.0)
    a, b, o = (str(tmp_path / n) for n in ('eq.json', 'ref.json', 'out.json'))
    _measure(a, 'NUSCENES_N008', ref * 1.02, True, 'NUSCENES_N008')
    _measure(b, 'NUSCENES_N008', ref, False, None)
    assert chk.gate(a, b, o) == 0
    _measure(a, 'NUSCENES_N008', ref * 1.2, True, 'NUSCENES_N008')
    assert chk.gate(a, b, o) == 1
    _measure(a, 'NUSCENES_N015', ref, True, 'NUSCENES_N015')   # blocks differ
    assert chk.gate(a, b, o) == 1


def test_eq_processor_thins_the_near_bin():
    """With EQ's MIN_HIST_BIN_FRACTION 0.0 the processor's rate in the 0-1.5-m bin is tgt / src (about 0.0002), not 1."""
    from types import SimpleNamespace
    from pcdet.datasets.processor.data_processor import DataProcessor
    pcfg = [p for p in load(EQ).DATA_CONFIGS.NUSCENES_N015.DATA_PROCESSOR if p.NAME == 'sample_points_hist_based'][0]
    src = np.array([2987.6, 16451.7, 0.0] + [8066.0] * 47)
    tgt = np.array([0.58, 678.82, 0.0] + [471.3] * 47)
    me = SimpleNamespace(hist_dist_src=src, hist_dist_tgt=tgt, hist_fg_src=None, hist_fg_tgt=None, hist_bg_src=None,
                         hist_bg_tgt=None)
    rate = DataProcessor.per_bin_sample_rate(me, pcfg)
    assert rate[0] == pytest.approx(0.58 / 2987.6) and rate[1] == pytest.approx(678.82 / 16451.7)
    assert rate[2] == 1.0 and np.isfinite(rate).all()
    old = DataProcessor.per_bin_sample_rate(me, {'MIN_HIST_BIN_FRACTION': 0.01})
    assert old[0] == 1.0   # the family's guard leaves the bin whole
