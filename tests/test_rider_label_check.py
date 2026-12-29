"""tools/analysis/rider_label_check.py: the footprint test and the per-key summary."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
from analysis.rider_label_check import inside_bev, rows_of_frames, summarise  # noqa: E402


def test_footprint_follows_the_yaw():
    box = (10.0, 5.0, 2.0, 0.6, np.pi / 2)          # length along +y
    assert list(inside_bev([(10.0, 5.9), (10.9, 5.0)], box, 0.0)) == [True, False]
    assert list(inside_bev([(10.45, 5.0)], box, 0.2)) == [True]


def test_rows_and_summary_count_pedestrians_inside():
    frames = [([('bicycle | with rider', 0, 0, 2.0, 0.6, 0.0, 1.7), ('bicycle | with rider', 9, 9, 2.0, 0.6, 0.0, 1.5)],
               [(0.1, 0.1)]),
              ([('bicycle | without', 0, 0, 2.0, 0.6, 0.0, 1.1)], [])]
    s = summarise(rows_of_frames(frames, 0.2))
    assert s['bicycle | with rider']['boxes'] == 2 and s['bicycle | with rider']['pedestrian_inside'] == 1
    assert s['bicycle | without']['share'] == 0.0
    assert s['bicycle | with rider']['height_p10_p50_p90'][1] == pytest.approx(1.6)
