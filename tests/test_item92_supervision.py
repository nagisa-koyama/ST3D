"""Item 92's tool (tools/analysis/item92_supervision.py; experiments_md 20261003_05 §5 item 92): the parts that need no
dataset. Run from the repo root."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item92_supervision as m  # noqa: E402


def axis_aligned_count(pts, boxes):
    """Membership for yaw-0 boxes (x, y, z, dx, dy, dz, yaw): enough to test the bookkeeping."""
    out = np.zeros((len(boxes), len(pts)), dtype=int)
    for k, b in enumerate(boxes):
        lo, hi = b[:3] - b[3:6] / 2, b[:3] + b[3:6] / 2
        out[k] = np.all((pts >= lo) & (pts <= hi), axis=1)
    return out


def test_band_edges():
    assert list(m.band_index([0.0, 9.99, 10.0, 69.99, 70.0, 150.0])) == [0, 0, 1, 6, 7, 7]
    assert len(m.BANDS) == 8


def test_frames_of():
    assert list(m.frames_of(5, None)) == [0, 1, 2, 3, 4]
    assert list(m.frames_of(5, 10)) == [0, 1, 2, 3, 4]
    f = m.frames_of(10000, 1000)
    assert len(f) == 1000 and f[0] == 0 and f[-1] == 9999


def test_frame_stats_counts_car_labels_only():
    car = 1
    boxes = np.array([[5, 0, 0, 2, 2, 2, 0, car],        # band 0, 2 points
                      [15, 0, 0, 2, 2, 2, 0, car],       # band 1, 0 points
                      [5, 5, 0, 2, 2, 2, 0, 2],          # a Pedestrian: ignored
                      [75, 0, 0, 2, 2, 2, 0, car]],      # band 7, 1 point
                     dtype=float)
    pts = np.array([[5, 0, 0], [5.5, 0.5, 0.5], [5, 5, 0], [75, 0, 0], [30, 0, 9]], dtype=float)
    c, r, pb = m.frame_stats(boxes, pts, car, axis_aligned_count, pc_range=[-80, -80, -5, 80, 80, 5])
    assert list(c) == [2, 0, 1]
    assert list(m.band_index(r)) == [0, 1, 7]
    assert list(pb) == [3, 0, 0, 0, 0, 0, 0, 1]              # the point at z = 9 is outside the range
    c, r, pb = m.frame_stats(np.zeros((0, 8)), pts, car, axis_aligned_count)
    assert len(c) == 0 and len(r) == 0


def test_summarise_share_and_check3():
    o = m.summarise([10, 20, 30, 5, 0], [5, 5, 5, 15, 75])
    assert o['pooled']['n'] == 5 and o['pooled']['zero'] == 1 and o['pooled']['median'] == 10
    assert o['bands']['0-10']['median'] == 20 and o['bands']['0-10']['q25'] == 15
    row = m.summarise([3, 4], [5, 15])
    sh = m.share(row, o)
    assert sh['pooled'] == pytest.approx(0.4) and sh['bands']['0-10'] == pytest.approx(1 / 3)
    assert sh['bands']['10-20'] == 1.0 and sh['bands']['20-30'] is None and sh['bands']['>=70'] == 0.0
    assert m.labels_within_o(row, o) == []
    more = m.summarise([1, 1], [15, 15])
    assert m.labels_within_o(more, o) == ['10-20: 2 labels > O 1']


def test_cfg_problems():
    logged = ['cfg.CLASS_NAMES: [\'Car\']', 'cfg.DATA_CONFIG.A: 1', 'cfg.DATA_CONFIG_TAR.B: 2', 'cfg.MODEL.X: 3']
    same = list(logged)
    assert m.cfg_problems(same, logged)[:2] == ([], [])
    newkey = same + ['cfg.DATA_CONFIG.NEW: 0']
    p, acc, n = m.cfg_problems(newkey, logged)
    assert p == [] and acc == ['now, key not in the run log: cfg.DATA_CONFIG.NEW: 0'] and n == 2
    changed = ['cfg.CLASS_NAMES: [\'Car\']', 'cfg.DATA_CONFIG.A: 2', 'cfg.DATA_CONFIG_TAR.B: 9']
    p, acc, _ = m.cfg_problems(changed, logged)
    assert len(p) == 2 and acc == []                          # A differs (both sides); DATA_CONFIG_TAR is not compared
    missing = ['cfg.CLASS_NAMES: [\'Car\']']
    assert m.cfg_problems(missing, logged)[0] == ['logged, differs or missing now: cfg.DATA_CONFIG.A: 1']


LOG = ('[t point_calibration.py 106 INFO]  point calibration: measured waymo over 1000 frames, 141469 pts/frame in range '
       'inside the voxel grid (z included)\n'
       '[t point_calibration.py 106 INFO]  point calibration: measured waymo over 1000 frames, 14485 pts/frame in range\n'
       '[t point_calibration.py 295 INFO]  point calibration: sample rate 0.06..1.00, below 1 in 49 of 50 bins, 1 bin(s) '
       'left uncorrected as under-populated\n')


def test_calib_values_and_tolerances():
    run = m.calib_values(LOG)
    assert run['measured'] == [('waymo', 1000, 141469), ('waymo', 1000, 14485)] and run['rate'] == [(0.06, 1.0, 49, 50)]
    assert m.calib_problems(run, run) == []
    near = dict(measured=[('waymo', 1000, 141469 + 1400), ('waymo', 1000, 14485 - 140)], rate=[(0.08, 0.98, 48, 50)])
    assert m.calib_problems(near, run) == []
    far = dict(measured=[('waymo', 1000, 141469 + 1500), ('waymo', 1000, 14485)], rate=[(0.06, 1.0, 49, 50)])
    assert len(m.calib_problems(far, run)) == 1
    off = dict(measured=run['measured'], rate=[(0.09, 1.0, 47, 50)])
    assert len(m.calib_problems(off, run)) == 1
    assert m.calib_problems(dict(measured=[], rate=[]), run)[0].startswith('calibration lines')


def test_table_reads_rows_against_o(tmp_path):
    def save(row, counts, rng, frame_ids, problems=()):
        meta = dict(job=1, cfg='c', n_frames=2, n_dataset=2, calibrated=False, problems=list(problems), accepted=[],
                    steps=[])
        np.savez(tmp_path / ('KITTI__%s.npz' % row), counts=np.array(counts), rng=np.array(rng, float),
                 frame=np.zeros(len(counts), int), aug_counts=np.array(counts), aug_rng=np.array(rng, float),
                 per_band=np.ones((2, 8)) * (2 if row == 'L' else 1), frames=np.arange(2),
                 frame_ids=np.array(frame_ids), meta=json.dumps(meta))
    save('O', [10, 20, 30, 40], [5, 5, 15, 25], ['a', 'b'])
    save('P', [1, 2], [5, 15], ['a', 'b'])
    save('L', [3, 4, 5], [5, 5, 15], ['a', 'b'])
    save('C1', [1, 1, 1], [15, 15, 15], ['a', 'c'])
    t = m.target_table(tmp_path, 'KITTI')
    assert t['rows']['P']['share']['pooled'] == pytest.approx(0.5) and t['rows']['P']['problems'] == []
    assert t['rows']['L']['share']['bands']['0-10'] == pytest.approx(1.0)
    assert t['L_over_P_points']['0-10'] == pytest.approx(2.0)
    c1 = t['rows']['C1']['problems']
    assert "check 0: frames differ from O's" in c1 and 'check 3: 10-20: 3 labels > O 1' in c1
    assert 'NOT READ' in m.report([t])
