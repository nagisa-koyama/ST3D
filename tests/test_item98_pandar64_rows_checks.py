"""Item 98 (experiments_md T05 §5 item 98): the config checks of the x4 Pandar64 rows P / L / C1
(tools/analysis/item98_pandar64_rows_checks.py). The real configs must pass, and each deliberately wrong config (one key off
its twin) must fail on the check that guards that key (bug_prevention_checklist rule 9). Run from the repo root with the
container's pytest; the census JSONs of CPU job 38580 and the CenterPoint cells' logs must be present, else the tests skip."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_pandar64_rows_checks as m  # noqa: E402

RP = ("DATA_CONFIG:\n    RING_PATTERN: {LABEL_CACHE: /home/koyama/data/pandaset_rings/v1, SPACING_DEG: 1.33, AZ_RES_DEG: %s, "
      "TARGET_FOV_DEG: [-30.67, 10.67]}\n")
PROC_C = """DATA_CONFIG:
    DATA_PROCESSOR:
        - NAME: mask_points_and_boxes_outside_range
          REMOVE_OUTSIDE_BOXES: True
        - NAME: sample_points_hist_based
          MIN_HIST_BIN_FRACTION: 0.01
        - NAME: sample_points
          NUM_POINTS: {'train': %d, 'test': %d}
        - NAME: drop_empty_gt_boxes
          MIN_POINTS: 1
        - NAME: shuffle_points
          SHUFFLE_ENABLED: {'train': True, 'test': False}
"""

# (row, YAML body under the row's own config, a substring of the check that must fail)
WRONG = {
    'P azimuth step 0.2': ('P', RP % '0.2', 'Q3: training block'),
    'C1 500 calibration frames': ('C1', 'DATA_CONFIG:\n    HIST_DIST_FRAMES: 500\n', 'Q3: training block'),
    'L CenterPoint reference': ('L', 'DATA_CONFIG:\n    HIST_DIST_REFERENCE_CFG: '
                                     'cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml\n', 'Q5: references'),
    'L not in grid': ('L', 'DATA_CONFIG:\n    HIST_DIST_IN_GRID: False\n', 'Q1: HIST_DIST_IN_GRID'),
    'C1 budget 20480': ('C1', PROC_C % (20480, 20480), 'B: Pandar64 C1 DATA_CONFIG budget'),
    'C1 thinning floor 0.05': ('C1', (PROC_C % (40960, 40960)).replace('0.01', '0.05'), 'Q4: thinning'),
    'P three sweeps': ('P', 'DATA_CONFIG:\n    MAX_SWEEPS: 3\n', 'Q4: MAX_SWEEPS'),
    'C1 x1 network': ('C1', 'MODEL:\n    BACKBONE_3D:\n        SA_CONFIG:\n            NPOINT_LIST: [[4096], [1024], [512], '
                            '[256], [-1], [256]]\n', 'Q2: NPOINT_LIST'),
    'P nuScenes ten sweeps': ('P', 'DATA_CONFIG_TAR:\n    MAX_SWEEPS: 10\n', 'Q6: DATA_CONFIG_TAR'),   # the block loads 1
    'L 30 epochs': ('L', 'OPTIMIZATION:\n    NUM_EPOCHS: 30\n', 'B: epochs'),
}


def _have_inputs():
    census = all(os.path.exists(os.path.join(m.CENSUS_DIR, '%s__DATA_CONFIG__train.json' % Path(f[0]).stem))
                 for f in m.ROWS.values())
    logs = all(m.log_lines(f[2]) is not None for f in m.ROWS.values())
    return census and logs


def test_real_rows_pass(monkeypatch):
    if not _have_inputs():
        pytest.skip('census JSONs of 38580 or the CenterPoint cells\' logs not present')
    monkeypatch.chdir(m.TOOLS)
    assert m.main([]) == 0


@pytest.mark.parametrize('case', sorted(WRONG))
def test_wrong_config_fails(case, tmp_path, monkeypatch):
    if not _have_inputs():
        pytest.skip('census JSONs of 38580 or the CenterPoint cells\' logs not present')
    monkeypatch.chdir(m.TOOLS)
    row, body, want = WRONG[case]
    real = m.ROWS[row][0]
    f = tmp_path / ('wrong_%s.yaml' % case.replace(' ', '_'))
    f.write_text('_BASE_CONFIG_: %s\n%s' % (real, body))
    fails = m.check_row(row, str(f), census_cfg=real, logs=False)
    assert fails, case
    assert any(want in x for x in fails), (case, fails)
    assert not m.check_row(row, real, logs=False), 'the real %s config must pass' % row


def test_same_rows_helper_of_the_calibration_check():
    np = pytest.importorskip('numpy')
    import item98_pandar64_calibration_check as cal
    a = np.arange(12, dtype=np.float32).reshape(4, 3)
    assert cal.same_rows(a, a[[2, 0, 3, 1]])
    assert not cal.same_rows(a, a[[2, 0, 3, 3]])            # a row twice, another missing
    assert not cal.same_rows(a, a[:3])
    b = a.copy(); b[1, 1] += 1e-3
    assert not cal.same_rows(a, b)
