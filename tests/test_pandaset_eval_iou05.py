"""IoU 0.5 audit (experiments_md T05 §5 item 99): pandaset_eval_protocols.py's opt-in loose-IoU scoring reads the official
evaluator's SECOND overlap block (Car BEV / 3D at IoU 0.5), not the first. One GT car and one detection shifted 1 m along
its length (4 m x 1.8 m boxes): IoU = 3 / 5 = 0.6, so the detection is a miss at 0.7 and a hit at 0.5."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.chdir(TOOLS)
    for p in (str(TOOLS), str(TOOLS / 'analysis')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pandaset_eval_protocols as m
    from kitti_eval_cpu import load_official_eval
    return m, load_official_eval()


def _frames(n=40, shift=1.0):   # distinct scores, enough GT for the 40 recall points
    gt, dets = [], []
    for i in range(n):
        box = np.array([[10.0 + i, 2.0, -1.0, 4.0, 1.8, 1.6, 0.0]], np.float32)
        gt.append({'frame_idx': i, 'gt_boxes': box, 'gt_names': np.array(['Car']), 'n_pts': np.array([50])})
        d = box.copy(); d[0, 0] += shift
        dets.append({'frame_id': i, 'boxes_lidar': d, 'name': np.array(['Car']), 'score': np.array([0.9 - 0.01 * i], np.float32)})
    return gt, dets


def test_loose_block_is_iou_05(tool):
    m, official = tool
    gt, dets = _frames()
    tight = m.score(gt, dets, False, 'as_scored', official, 'Car')
    loose = m.score(gt, dets, False, 'as_scored', official, 'Car', loose=True)
    assert tight[0] < 1 and tight[1] < 1           # IoU 0.6 < 0.7: a miss
    assert loose[0] > 95 and loose[1] > 95         # IoU 0.6 >= 0.5: a hit (97.5 is the R40 maximum here)


def test_exact_boxes_score_100_at_both(tool):
    m, official = tool
    gt, dets = _frames(shift=0.0)
    assert min(m.score(gt, dets, False, 'as_scored', official, "Car")) > 95
    assert min(m.score(gt, dets, False, 'as_scored', official, "Car", loose=True)) > 95


def test_parser_refuses_a_result_without_the_block(tool):
    m, _ = tool
    with pytest.raises(ValueError):
        m.ap_at_loose_iou('Car AP_R40@0.70, 0.70, 0.70:\nbbox AP:1,1,1\nbev  AP:1,1,1\n3d   AP:1,1,1\n')
