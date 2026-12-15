"""Item 131 D1: pseudo-label quality against KITTI labels (experiments_md T05 §5 item 131).
These tests fail without tools/analysis/item131_pl_quality.py."""
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item131_pl_quality as M  # noqa: E402


def _calib(f=500.0, cx=600.0, cy=180.0):
    # LiDAR (x forward, y left, z up) -> camera (x right, y down, z forward); KITTI infos hold 4 x 4 matrices.
    tr = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
    p2 = np.array([[f, 0, cx, 0], [0, f, cy, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    return {'R0_rect': np.eye(4), 'Tr_velo_to_cam': tr, 'P2': p2}


def _aa_bev_iou(a, b):
    """Axis-aligned BEV IoU (heading ignored), enough for the boxes below."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros((len(a), len(b)))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            ix = max(0.0, min(p[0] + p[3] / 2, q[0] + q[3] / 2) - max(p[0] - p[3] / 2, q[0] - q[3] / 2))
            iy = max(0.0, min(p[1] + p[4] / 2, q[1] + q[4] / 2) - max(p[1] - p[4] / 2, q[1] - q[4] / 2))
            inter = ix * iy
            out[i, j] = inter / (p[3] * p[4] + q[3] * q[4] - inter)
    return out


def _box(x, y, label=1, score=0.9, dx=4.0, dy=2.0):
    return [x, y, 0.0, dx, dy, 1.5, 0.0, label, score]


def test_fov_keeps_points_in_front_inside_the_image_only():
    xyz = np.array([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [10.0, 20.0, 0.0], [30.0, 5.0, -1.0]])
    m = M.in_fov(xyz, _calib(), (375, 1242))
    assert m.tolist() == [True, False, False, True]
    assert M.in_fov(np.zeros((0, 3)), _calib(), (375, 1242)).shape == (0,)


def test_one_to_one_matching_takes_the_higher_score_first():
    iou = np.array([[0.8], [0.9]])
    tp, used = M.match_one_to_one(iou, np.array([0.3, 0.6]), 0.7)
    assert tp.tolist() == [False, True] and used.tolist() == [True]
    tp, used = M.match_one_to_one(np.zeros((2, 0)), np.array([0.3, 0.6]), 0.7)
    assert tp.tolist() == [False, False] and used.tolist() == []


def test_frame_counts_split_true_near_and_background_positives():
    ps = np.array([
        _box(20, 0, score=0.9),            # on the Car label: true positive
        _box(20.5, 0, score=0.5),          # duplicate of it: near, one duplicate pair
        _box(30, 5, score=0.8),            # on the Van label: near
        _box(40, -8, score=0.7),           # nothing labelled there: background
        _box(25, 3, label=-1, score=0.4),  # ignored Car box: counted as ignored, never as a positive
        _box(15, 2, label=2, score=0.6, dx=0.6, dy=0.6),  # Pedestrian on its label
    ])
    gtb = np.array([_box(20, 0)[:7], _box(30, 5)[:7], _box(15, 2, dx=0.6, dy=0.6)[:7]])
    gtn = np.array(['Car', 'Van', 'Pedestrian'])
    car = M.frame_stats(ps, gtb, gtn, 1, 'Car', _aa_bev_iou, (0.5, 0.7))
    assert car == {'pos': 4, 'ign': 1, 'gt': 1, 'tp@0.5': 1, 'rec@0.5': 1, 'tp@0.7': 1, 'rec@0.7': 1,
                   'near': 2, 'bg': 1, 'dup_pairs': 1}
    ped = M.frame_stats(ps, gtb, gtn, 2, 'Pedestrian', _aa_bev_iou, (0.5,))
    assert ped['pos'] == 1 and ped['gt'] == 1 and ped['tp@0.5'] == 1 and ped['rec@0.5'] == 1


def test_frame_without_labels_or_positives():
    empty = np.zeros((0, 9))
    car = M.frame_stats(empty, np.zeros((0, 7)), np.array([], dtype=str), 1, 'Car', _aa_bev_iou, (0.5, 0.7))
    assert car['pos'] == 0 and car['gt'] == 0 and car['tp@0.7'] == 0 and car['bg'] == 0 and car['dup_pairs'] == 0
    ps = np.array([_box(20, 0)])
    car = M.frame_stats(ps, np.zeros((0, 7)), np.array([], dtype=str), 1, 'Car', _aa_bev_iou, (0.5, 0.7))
    assert car['pos'] == 1 and car['bg'] == 1 and car['near'] == 0


def test_pass_files_lets_a_resume_directory_override_earlier_passes(tmp_path):
    a = tmp_path / 'run-20261213_000000-aaaa' / 'files' / 'ps_label'
    b = tmp_path / 'run-20261214_000000-bbbb' / 'files' / 'ps_label'
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    for k in (0, 2, 22):
        (a / ('ps_label_e%d.pkl' % k)).write_bytes(b'')
    for k in (22, 24):
        (b / ('ps_label_e%d.pkl' % k)).write_bytes(b'')
    files = M.pass_files(['aaaa', 'bbbb'], base=str(tmp_path))
    assert list(files) == [0, 2, 22, 24]
    assert '-bbbb' in files[22] and '-aaaa' in files[2]
