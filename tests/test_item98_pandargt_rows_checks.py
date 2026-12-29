"""Item 98 (experiments_md T05 §5 item 98): the config checks of the x4 PandarGT rows P / L / C1
(tools/analysis/item98_pandargt_rows_checks.py). The real configs must pass, and each deliberately wrong config (one key off
the twin) must fail on the check that guards that key (bug_prevention_checklist rule 9). Run from the repo root with the
container's pytest; the census JSONs of CPU job 38579, item 73's stats.json and the CenterPoint cells' logs must be present,
else the tests that need them skip."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_pandargt_rows_checks as m  # noqa: E402

PROC = """    DATA_PROCESSOR:
        - NAME: mask_points_and_boxes_outside_range
          REMOVE_OUTSIDE_BOXES: True
        - NAME: sample_points
          NUM_POINTS: {'train': %d, 'test': %d}
        - NAME: drop_empty_gt_boxes
          MIN_POINTS: 1
        - NAME: shuffle_points
          SHUFFLE_ENABLED: {'train': True, 'test': False}
"""
PROC_NO_RECOUNT = """    DATA_PROCESSOR:
        - NAME: mask_points_and_boxes_outside_range
          REMOVE_OUTSIDE_BOXES: True
        - NAME: sample_points
          NUM_POINTS: {'train': 4096, 'test': 4096}
        - NAME: shuffle_points
          SHUFFLE_ENABLED: {'train': True, 'test': False}
"""
LAT = "ORIGIN: [1.2202, -0.0013, 1.8727], EL0: -30.67, EL_STEP: %s, N_LINES: 32, AZ_RES: 0.332, TOL: 0.15"
EDGES = '[0, 10, 20, 30, 40, 50, 60, 70, 1000]'
RATE = [0.4397, 0.0343, 0.0231, 0.0161, 0.0122, 0.0096, 0.0103, 0.0072]

# (row, YAML body under the row's own config, a substring of the check that must fail)
WRONG = {
    'P line spacing 1.30': ('P', 'DATA_CONFIG:\n    TRAIN_FACTOR_SWAP:\n        LATTICE_THIN: {%s}\n' % (LAT % '1.30'),
                            'G2: TRAIN_FACTOR_SWAP = CenterPoint P'),
    'L edges of 5 m': ('L', 'DATA_CONFIG:\n    TRAIN_FACTOR_SWAP:\n        LATTICE_COUNT: {%s, EDGES: %s}\n' % (
        LAT % '1.33', [0, 5, 10, 15, 20, 30, 40, 50, 60, 70, 1000]), 'G2: TRAIN_FACTOR_SWAP = CenterPoint L'),
    'C1 one rate off': ('C1', 'DATA_CONFIG:\n    TRAIN_FACTOR_SWAP:\n        RANGE_KEEP: {EDGES: %s, RATE: %s}\n' % (
        EDGES, RATE[:2] + [0.0331] + RATE[3:]), 'G6: RANGE_KEEP'),
    'C1 budget 8192': ('C1', 'DATA_CONFIG:\n' + PROC % (8192, 8192), 'B: budget'),
    'P x1 network': ('P', "MODEL:\n    BACKBONE_3D:\n        SA_CONFIG:\n            NPOINT_LIST: [[4096], [1024], [512], [256], [-1], "
                          "[256]]\n", 'G5: MODEL'),
    'L eval over 360 deg': ('L', 'DATA_CONFIG_TAR:\n    EVAL_FOV_FILTER: False\n', 'G5: DATA_CONFIG_TAR'),
    'C1 trained on Pandar64': ('C1', 'DATA_CONFIG:\n    LIDAR_DEVICE: 0\n', 'G3: training block'),
    'P recount removed': ('P', 'DATA_CONFIG:\n' + PROC_NO_RECOUNT, 'G4: steps'),
    'L 30 epochs': ('L', 'OPTIMIZATION:\n    NUM_EPOCHS: 30\n', 'G5: epochs'),
    'P Pandar64 mean sizes': ('P', "MODEL:\n    POINT_HEAD:\n        TARGET_CONFIG:\n            BOX_CODER_CONFIG: {'angle_bin_num': 12, "
                                   "'use_mean_size': True, 'mean_size': [[4.51, 1.92, 1.69], [0.85, 0.82, 1.80], "
                                   "[2.14, 0.71, 1.42]]}\n", 'G5: NPOINT_LIST x4, mean_size'),
}


def _have_inputs():
    census = all(os.path.exists(os.path.join(m.CENSUS_DIR, '%s__DATA_CONFIG__train.json' % Path(f).stem))
                 for f, _, _ in m.ROWS.values())
    logs = all(m.log_lines(j) is not None for _, _, j in m.ROWS.values())
    return census and logs and os.path.exists(m.STATS_JSON) and os.path.exists(m.O_EVAL_CENSUS)


def test_expected_swaps_from_stats():
    stats = {'edges': [0, 10, 1000], 'density': {'rate': [0.43967, 0.034259]},
             'pandargt': {'origin_loader_frame': [1.22017525, -0.00134609, 1.87269982],
                          'lattice': {'params': {'EL0': -30.67, 'EL_STEP': 1.33, 'N_LINES': 32, 'AZ_RES': 0.332, 'TOL': 0.15}}}}
    exp = m.expected_swaps(stats)
    assert exp['C1'] == {'RANGE_KEEP': {'EDGES': [0, 10, 1000], 'RATE': [0.4397, 0.0343]}}
    assert exp['P']['LATTICE_THIN']['ORIGIN'] == [1.2202, -0.0013, 1.8727]
    assert exp['L']['LATTICE_COUNT']['EDGES'] == [0, 10, 1000] and exp['L']['LATTICE_COUNT']['TOL'] == 0.15
    assert 'EDGES' not in exp['P']['LATTICE_THIN']


def test_real_rows_pass(monkeypatch):
    if not _have_inputs():
        pytest.skip('census JSONs of 38579, stats.json or the CenterPoint cells\' logs not present')
    monkeypatch.chdir(m.TOOLS)
    assert m.main([]) == 0


@pytest.mark.parametrize('case', sorted(WRONG))
def test_wrong_config_fails(case, tmp_path, monkeypatch):
    if not _have_inputs():
        pytest.skip('census JSONs of 38579, stats.json or the CenterPoint cells\' logs not present')
    monkeypatch.chdir(m.TOOLS)
    row, body, want = WRONG[case]
    real = m.ROWS[row][0]
    f = tmp_path / ('wrong_%s.yaml' % case.replace(' ', '_'))
    f.write_text('_BASE_CONFIG_: %s\n%s' % (real, body))
    fails = m.check_row(row, str(f), census_cfg=real)
    assert fails, case
    assert any(want in x for x in fails), (case, fails)
    assert not m.check_row(row, real), 'the real %s config must pass' % row
