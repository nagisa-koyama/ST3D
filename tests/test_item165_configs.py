"""Item 165 (experiments_md T05 §5 item 165): IA-SSD's single-sweep-density control for accumulation on N->K.

- EQ differs from the accumulation run's training config (item 123, 40374 / 40375) only in, per platform, the HIST keys and the
  point steps; the point steps are A1's (30422 / 30491, budget included) plus the per-bin thinning before the budget.
- The unthinned config is EQ without the HIST keys and the thinning; the count reference is the unthinned config at 1 sweep.
- The crop twin scores with the model of EQ and with the target block of A1's and R's crop twins.
- train.py's own guard accepts the budget after the thinning, and the calibration removes exactly that budget.
- The pure helpers of analysis/item165_checks.py.
"""
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402
import item165_checks as chk  # noqa: E402

D = 'cfgs/da-ieee-access-analysis/item165/iassd-item165-'
PC = 'cfgs/da-ieee-access-pointrcnn/'
EQ, PLAIN = D + 'eq-nuscenes2kitti.yaml', D + 'accplain-nuscenes2kitti.yaml'
REF, IDN, CROP = D + '1sweep-reference.yaml', D + 'eq-identity-nuscenes2kitti.yaml', D + 'eq-nuscenes2kitti-fovtar.yaml'
R, R_CROP = PC + 'iassd-accum-procdepth-recount-pb-nuscenes2kitti.yaml', PC + 'iassd-accum-procdepth-recount-pb-nuscenes2kitti-fovtar.yaml'
A1, A1_CROP = PC + 'iassd-sourceonly-recount-pb-nuscenes2kitti.yaml', PC + 'iassd-sourceonly-recount-pb-nuscenes2kitti-fovtar.yaml'
BLOCKS = ['NUSCENES_N008', 'NUSCENES_N015']
HIST = {'HIST_DIST_ON_THE_FLY': True, 'HIST_DIST_BEFORE_POINT_BUDGET': True, 'HIST_DIST_IN_GRID': True, 'HIST_DIST_FRAMES': 1000,
        'HIST_DIST_BINS': 50, 'HIST_DIST_MAX_DIST': 75.0}
THIN = {'NAME': 'sample_points_hist_based', 'MIN_HIST_BIN_FRACTION': 0.0}


def load(rel):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return cfg_from_yaml_file(rel, EasyDict())
    finally:
        os.chdir(cwd)


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def test_eq_is_the_accumulation_run_with_a1s_point_steps_and_the_thinning():
    e, r, a = plain(load(EQ)), plain(load(R)), plain(load(A1))
    assert list(e['DATA_CONFIGS']) == list(r['DATA_CONFIGS']) == BLOCKS
    steps = a['DATA_CONFIG']['DATA_PROCESSOR']
    assert [p['NAME'] for p in steps] == ['mask_points_and_boxes_outside_range', 'sample_points', 'drop_empty_gt_boxes', 'shuffle_points']
    assert steps[1]['NUM_POINTS'] == {'train': 28672, 'test': 28672}
    for b in BLOCKS:
        eb, rb = e['DATA_CONFIGS'][b], r['DATA_CONFIGS'][b]
        for k, v in HIST.items():
            assert eb.pop(k) == v and k not in rb
        assert eb.pop('HIST_DIST_REFERENCE_CFG') == REF and eb.pop('HIST_DIST_REFERENCE_BLOCK') == b
        assert eb.pop('DATA_PROCESSOR') == [steps[0], THIN] + steps[1:]
        rb.pop('DATA_PROCESSOR')
        assert eb['MAX_SWEEPS'] == {'NUSCENES_N008': 22, 'NUSCENES_N015': 17}[b] and eb['GT_BOXES_MOTION_COMPENSATION'] is True
    assert e == r


def test_eq_shares_network_recipe_and_scoring_with_a1():
    e, a = plain(load(EQ)), plain(load(A1))
    for k in ('MODEL', 'OPTIMIZATION', 'CLASS_NAMES', 'ONTOLOGY', 'DATA_CONFIG_TAR'):
        assert e[k] == a[k], k
    assert e['MODEL']['BACKBONE_3D']['SA_CONFIG']['NPOINT_LIST'][0] == [4096] and e['OPTIMIZATION']['NUM_EPOCHS'] == 20


def test_reference_and_unthinned_config():
    p, e, f = plain(load(PLAIN)), plain(load(EQ)), plain(load(REF))
    for b in BLOCKS:
        eb = e['DATA_CONFIGS'][b]
        for k in list(HIST) + ['HIST_DIST_REFERENCE_CFG', 'HIST_DIST_REFERENCE_BLOCK']:
            eb.pop(k)
        eb['DATA_PROCESSOR'].remove(THIN)
    assert p == e
    for b in BLOCKS:
        assert f['DATA_CONFIGS'][b].pop('MAX_SWEEPS') == 1
        p['DATA_CONFIGS'][b].pop('MAX_SWEEPS')
    assert f == p


def test_identity_differs_only_in_the_reference():
    a, b = plain(load(IDN)), plain(load(EQ))
    for blk in BLOCKS:
        assert a['DATA_CONFIGS'][blk].pop('HIST_DIST_REFERENCE_CFG') == PLAIN
        assert b['DATA_CONFIGS'][blk].pop('HIST_DIST_REFERENCE_CFG') == REF
    assert a == b


def test_crop_twin_scores_as_table_5s_rows():
    c, e, a, r = plain(load(CROP)), plain(load(EQ)), plain(load(A1_CROP)), plain(load(R_CROP))
    assert c['DATA_CONFIG_TAR'] == a['DATA_CONFIG_TAR'] == r['DATA_CONFIG_TAR']
    assert c['MODEL'] == e['MODEL'] == a['MODEL'] == r['MODEL']
    c.pop('DATA_CONFIG_TAR'); e.pop('DATA_CONFIG_TAR')
    assert c == e


def test_the_budget_guard_and_the_calibration_remove_this_budget():
    from types import SimpleNamespace
    from functools import partial
    from pcdet.datasets.point_calibration import _point_budget_off, point_budget_after_correction
    from pcdet.datasets.processor.data_processor import DataProcessor
    steps = load(EQ).DATA_CONFIGS.NUSCENES_N008.DATA_PROCESSOR
    assert point_budget_after_correction(steps)
    q = [partial(getattr(DataProcessor, p.NAME), None, config=p) for p in steps]
    ds = SimpleNamespace(data_augmentor=None, data_processor=SimpleNamespace(data_processor_queue=q))
    with _point_budget_off(ds):
        assert [f.func.__name__ for f in ds.data_processor.data_processor_queue] == \
            [p.NAME for p in steps if p.NAME != 'sample_points']
    assert ds.data_processor.data_processor_queue is q


def test_identity_verdict():
    p, b = np.arange(12, dtype=np.float32).reshape(4, 3), np.ones((2, 8), dtype=np.float32)
    assert chk.same_entry(dict(points=p, gt_boxes=b), dict(points=p.copy(), gt_boxes=b.copy())) == []
    assert chk.same_entry(dict(points=p, gt_boxes=b), dict(points=p[:3], gt_boxes=b)) == ['points']
    assert chk.same_entry(dict(points=p, gt_boxes=b), dict(points=p, gt_boxes=b * 2)) == ['gt_boxes']


def test_count_verdict():
    ref = np.full(15, 100.0)
    assert chk.count_verdict(ref * 1.05, ref)['passed']
    eq = ref.copy(); eq[3] = 89.0
    assert not chk.count_verdict(eq, ref)['passed']
    eq = ref.copy(); eq[14] = 900.0                       # 70-75 m is outside the reading
    assert chk.count_verdict(eq, ref)['passed']


def test_emptied_boxes_count():
    before, after = np.array([3, 0, 5, 1]), np.array([1, 0, 0, 0])
    cls = np.array([1, 1, 1, 2])
    assert chk.emptied(cls, before, after, 3) == {1: (2, 1), 2: (1, 1), 3: (0, 0)}   # class: (held points before, emptied)


def test_launcher_limits_the_threads_of_every_process_before_the_training_starts():
    """Without the limit numpy's BLAS runs one thread per CPU in every loader process: 3.4 times slower (jobs 44456 / 44457)."""
    s = open(os.path.join(TOOLS, 'scripts', '_item165_launch.sh')).read()
    limits = [l for l in s.splitlines() if l.startswith('THREADS=')]
    assert len(limits) == 1
    assert all(f'{k}_NUM_THREADS=1' in limits[0] for k in ('OMP', 'MKL', 'OPENBLAS'))
    wrap = [l for l in s.splitlines() if '--wrap=' in l][0]
    assert wrap.index('export $THREADS;') < wrap.index('run_sourceonly_2gpu.sh')
