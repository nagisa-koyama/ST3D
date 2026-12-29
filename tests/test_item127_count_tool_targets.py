"""arm_point_count_bins.py's training-target columns added for item 127 (experiments_md T05 §5 item 127): boxes per class
from gt_boxes[:, 7] (sentinel labels -1 / -99 and 0 are never counted as a class) and points per Car box. CPU only."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import _init_path  # noqa: F401,E402
import arm_point_count_bins as A  # noqa: E402


def box(x, label):
    return [x, 0, 0, 4, 2, 2, 0, label]


def test_class_counts_ignore_sentinels():
    b = np.array([box(0, 1), box(5, 1), box(10, 2), box(15, -1), box(20, -99), box(25, 0), box(30, 3)], np.float32)
    assert A.class_counts(b, 3) == [2, 1, 1]
    assert A.class_counts(None, 3) == [0, 0, 0] and A.class_counts(np.zeros((0, 8), np.float32), 3) == [0, 0, 0]


def test_car_points_counts_points_in_car_boxes_only():
    pts = np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [10, 0, 0, 0], [50, 0, 0, 0]], np.float32)
    b = np.array([box(0, 1), box(10, 2), box(50, 1)], np.float32)
    assert A.car_points({'points': pts, 'gt_boxes': b}) == [2, 1]
    assert A.car_points({'points': pts, 'gt_boxes': np.array([box(10, 2)], np.float32)}) == []
