"""Item 185 b: only detections near a moving car are left out, and the reach grows with its speed."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT))
import _init_path  # noqa: F401,E402
from analysis.item185b_static_only import keep_detections  # noqa: E402


def test_reach():
    moving = np.array([[10.0, 0, 0, 4, 2, 1.6, 0]]); det = np.zeros((4, 7)); det[:, 0] = [10, 14.5, 17, 30]
    assert keep_detections(det, moving, np.array([2.0]), 0.5).tolist() == [False, False, True, True]            # 2 + 2 + 1 m
    assert keep_detections(det, moving, np.array([10.0]), 0.5).tolist() == [False, False, False, True]          # 2 + 2 + 5 m
    assert keep_detections(det, moving, np.array([np.nan]), 0.5).tolist() == [False, False, False, True]        # unknown: 15 m/s
    assert keep_detections(det, moving[:0], np.zeros(0), 0.5).all() and len(keep_detections(det[:0], moving, np.array([1.5]), 0.5)) == 0
