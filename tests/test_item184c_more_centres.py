"""Item 184 C: the eight detectors exist, each is scored with its own source's box sizes, and N4 is four times TT's centres."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools')); sys.path.insert(0, str(ROOT))
import _init_path  # noqa: F401,E402
from analysis.item184c_more_centres import CKPT, GROUPS, ROWS, same_boxes  # noqa: E402


def test_rows_and_configs():
    from analysis.item179_activations import load_cfg
    assert sorted(r for _, v in GROUPS.values() for r in v) == sorted(ROWS) and len(set(CKPT.values())) == 8 and all((r, s) in CKPT for r in ROWS for s in (666, 667))
    here = os.getcwd(); os.chdir(ROOT / 'tools')
    try:
        c = {g: load_cfg(p) for g, (p, _) in GROUPS.items()}
    finally:
        os.chdir(here)
    size = {g: v.MODEL.POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG['mean_size'][0] for g, v in c.items()}; assert size['waymo'][0] == 4.80 and size['nuscenes'][0] == 4.63
    for v in c.values():
        assert v.DATA_CONFIG_TAR.DATASET == 'WaymoDataset' and v.DATA_CONFIG_TAR.SAMPLED_INTERVAL['test'] == 5 and [n[0] for n in v.MODEL.BACKBONE_3D.SA_CONFIG.NPOINT_LIST[:4]] == [4096, 1024, 512, 256]


def test_same_boxes():
    torch = pytest.importorskip('torch'); a = [{'pred_boxes': torch.ones(2, 7), 'pred_scores': torch.ones(2)}]; b = [{'pred_boxes': torch.ones(2, 7), 'pred_scores': torch.tensor([1.0, 0.9])}]
    assert same_boxes(a, a) and not same_boxes(a, b)
