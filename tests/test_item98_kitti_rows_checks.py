"""Item 98 (experiments_md T05 §5 item 98): the config checks of the x4 KITTI rows P / L / C1
(tools/analysis/item98_kitti_rows_checks.py). The real configs must pass, and each deliberately wrong config (one key off
the twin) must fail on the check that guards that key. Run from the repo root with the container's pytest; the census
JSONs of CPU job 38536 and the CenterPoint cells' logs must be present, else the tests that need them skip."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_kitti_rows_checks as m  # noqa: E402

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
PROC_SWAPPED = """    DATA_PROCESSOR:
        - NAME: mask_points_and_boxes_outside_range
          REMOVE_OUTSIDE_BOXES: True
        - NAME: drop_empty_gt_boxes
          MIN_POINTS: 1
        - NAME: sample_points
          NUM_POINTS: {'train': 4096, 'test': 4096}
        - NAME: shuffle_points
          SHUFFLE_ENABLED: {'train': True, 'test': False}
"""
L_RATE = [0.2229, 0.1679, 0.1756, 0.1806, 0.1739, 0.1652, 0.1614, 0.1507, 0.1349, 0.1241, 0.1209, 0.1214, 0.1233, 0.1257,
          0.1264, 0.1263, 0.1265, 0.127, 0.1259, 0.1279, 0.1273, 0.1267, 0.1271, 0.1275, 0.1288, 0.1287, 0.1289, 0.1292,
          0.1299, 0.128, 0.1302, 0.1311, 0.1304, 0.1316, 0.129, 0.1311, 0.1314, 0.1325, 0.1347, 0.131, 0.1327, 0.139, 0.1422,
          0.1429, 0.1428, 0.1446, 0.146, 0.1439, 0.1462, 0.1531]
EDGES = [round(1.5 * i, 1) for i in range(51)]

# (row, YAML body under the row's own config, a substring of the check that must fail)
WRONG = {
    'P lattice spacing 1.30': ('P', 'DATA_CONFIG:\n    TRAIN_FACTOR_SWAP:\n        RING_THIN: {MODE: pattern, SPACING_DEG: 1.30, '
                                    'AZ_RES_DEG: 0.332}\n', 'K2: TRAIN_FACTOR_SWAP = CenterPoint P'),
    'L one rate off': ('L', 'DATA_CONFIG:\n    TRAIN_FACTOR_SWAP:\n        RANGE_KEEP:\n            EDGES: %s\n            RATE: %s\n'
                       % (EDGES, L_RATE[:5] + [0.1752] + L_RATE[6:]), 'K6: RANGE_KEEP'),
    'C1 budget 8192': ('C1', 'DATA_CONFIG:\n' + PROC % (8192, 8192), 'B: budget'),
    'P x1 network': ('P', "MODEL:\n    BACKBONE_3D:\n        SA_CONFIG:\n            NPOINT_LIST: [[4096], [1024], [512], [256], [-1], "
                          "[256]]\n", 'K5: MODEL'),
    'C1 eval budget 16384': ('C1', 'DATA_CONFIG_TAR:\n' + PROC.replace(
        "        - NAME: drop_empty_gt_boxes\n          MIN_POINTS: 1\n", '') % (16384, 16384), 'K5: DATA_CONFIG_TAR'),
    'L uncropped': ('L', 'DATA_CONFIG:\n    FOV_POINTS_ONLY: False\n', 'K3: training block'),
    'P recount before the budget': ('P', 'DATA_CONFIG:\n' + PROC_SWAPPED, 'K4: steps'),
    'C1 30 epochs': ('C1', 'OPTIMIZATION:\n    NUM_EPOCHS: 30\n', 'K5: epochs'),
    'P Lyft-40 mean sizes': ('P', "MODEL:\n    POINT_HEAD:\n        TARGET_CONFIG:\n            BOX_CODER_CONFIG: {'angle_bin_num': 12, "
                                  "'use_mean_size': True, 'mean_size': [[4.75, 1.92, 1.71], [0.78, 0.75, 1.75], "
                                  "[1.77, 0.61, 1.42]]}\n", 'K5: NPOINT_LIST x4, mean_size'),
}


def _have_inputs():
    census = all(os.path.exists(os.path.join(m.CENSUS_DIR, '%s__DATA_CONFIG__train.json' % Path(f).stem))
                 for f, _, _ in m.ROWS.values())
    logs = all(m.log_lines(j) is not None for _, _, j in m.ROWS.values())
    return census and logs


def test_same_values_and_flat():
    assert m.same_values({'R': {'RATE': [1, 0.5]}}, {'R': {'RATE': [1.0, 0.5]}})
    assert not m.same_values({'R': {'RATE': [1, 0.5]}}, {'R': {'RATE': [1.0, 0.51]}})
    assert not m.same_values({'R': {'RATE': [1, 0.5]}}, {'R': {'RATE': [1.0, 0.5], 'EDGES': [0, 1]}})
    assert not m.same_values({'RING_THIN': {'MODE': 'pattern'}}, {'RING_THIN': {'MODE': 'rows'}})
    assert m.flat({'A': {'B': 1, 'C': {'D': [2]}}}) == {'A.B': 1, 'A.C.D': [2]}


def test_logged_swap_reads_the_cfg_dump():
    lines = ['[2026-11-08 02:00:23,503  train.py 172  INFO]  cfg_file         cfgs/x.yaml',
             '[2026-11-08 02:00:23,504  train.py 172  INFO]  seed             666',
             'cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP = edict()',
             '[2026-11-08 02:00:23,506  config.py 13  INFO]  cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP.RING_THIN.MODE: pattern',
             '[2026-11-08 02:00:23,506  config.py 13  INFO]  cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP.RING_THIN.SPACING_DEG: 1.33',
             '[2026-11-08 02:00:23,506  config.py 13  INFO]  cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP.RING_THIN.AZ_RES_DEG: 0.332']
    assert m.logged_swap(lines) == ('cfgs/x.yaml', '666', {'RING_THIN': {'MODE': 'pattern', 'SPACING_DEG': 1.33,
                                                                         'AZ_RES_DEG': 0.332}})
    assert not m.same_values(m.logged_swap(lines)[2], {'RING_THIN': dict(m.P_RING_THIN, SPACING_DEG=1.30)})
    assert m.logged_swap(lines[1:])[0] is None, 'no train.py cfg_file line, no config'


def test_real_rows_pass(monkeypatch):
    if not _have_inputs():
        pytest.skip('census JSONs of 38536 or the CenterPoint cells\' logs not present')
    monkeypatch.chdir(m.TOOLS)
    assert m.main([]) == 0


@pytest.mark.parametrize('case', sorted(WRONG))
def test_wrong_config_fails(case, tmp_path, monkeypatch):
    if not _have_inputs():
        pytest.skip('census JSONs of 38536 or the CenterPoint cells\' logs not present')
    monkeypatch.chdir(m.TOOLS)
    row, body, want = WRONG[case]
    real = m.ROWS[row][0]
    f = tmp_path / ('wrong_%s.yaml' % case.replace(' ', '_'))
    f.write_text('_BASE_CONFIG_: %s\n%s' % (real, body))
    fails = m.check_row(row, str(f), census_cfg=real)
    assert fails, case
    assert any(want in x for x in fails), (case, fails)
    assert not m.check_row(row, real), 'the real %s config must pass' % row
