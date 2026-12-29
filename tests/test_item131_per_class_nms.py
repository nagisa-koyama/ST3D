"""Per-class NMS for CenterHead (experiments_md T05 item 131): POST_PROCESSING.PER_CLASS_NMS.

The released ST3D++ trains one model per class, each with NMS 0.01 among its own boxes. Our CenterHead predicts three
classes from one head and ran class-agnostic NMS, so at 0.01 a Pedestrian next to a Car would be suppressed. With the
opt-in key the head runs NMS within each class. Absent = unchanged.

CPU only: `.cuda()` and the GPU NMS kernel are replaced by CPU equivalents (yaw-0 boxes, exact axis-aligned BEV IoU);
the head is built as in test_center_head_ignore_regions.py.
"""
import math
import sys
from pathlib import Path

import pytest
import torch
from easydict import EasyDict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_center_head_ignore_regions import FMAP, RANGE, STRIDE, _head, _pix  # noqa: E402

from pcdet.models.model_utils import model_nms_utils  # noqa: E402
from pcdet.ops.iou3d_nms import iou3d_nms_utils  # noqa: E402


def _bev_iou(a, b):
    """Exact BEV IoU of two yaw-0 boxes [x, y, z, dx, dy, dz, ...]."""
    ix = max(0.0, min(a[0] + a[3] / 2, b[0] + b[3] / 2) - max(a[0] - a[3] / 2, b[0] - b[3] / 2))
    iy = max(0.0, min(a[1] + a[4] / 2, b[1] + b[4] / 2) - max(a[1] - a[4] / 2, b[1] - b[4] / 2))
    inter = ix * iy
    return inter / (a[3] * a[4] + b[3] * b[4] - inter)


def _nms_cpu(boxes, scores, thresh, pre_maxsize=None, **kwargs):
    """nms_gpu's contract on the CPU: indices into `boxes`, highest score first."""
    order = scores.sort(0, descending=True)[1]
    if pre_maxsize is not None:
        order = order[:pre_maxsize]
    keep = []
    for i in order.tolist():
        if all(_bev_iou(boxes[i].tolist(), boxes[j].tolist()) <= thresh for j in keep):
            keep.append(i)
    return torch.tensor(keep, dtype=torch.long), None


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)
    monkeypatch.setattr(iou3d_nms_utils, 'nms_gpu', _nms_cpu)


def _nms_cfg(thresh):
    return EasyDict({'NMS_TYPE': 'nms_gpu', 'NMS_THRESH': thresh, 'NMS_PRE_MAXSIZE': 4096, 'NMS_POST_MAXSIZE': 500})


# Car 4.0 x 1.8 at the origin; a second Car 0.8 m ahead (BEV IoU 0.667); a Pedestrian 0.8 x 0.8 beside the first Car
# (BEV IoU 0.054); a Cyclist far away.
BOXES = torch.tensor([[0.0, 0.0, 0.0, 4.0, 1.8, 1.6, 0.0],
                      [0.8, 0.0, 0.0, 4.0, 1.8, 1.6, 0.0],
                      [0.0, 0.8, 0.0, 0.8, 0.8, 1.7, 0.0],
                      [5.2, 5.2, 0.0, 1.8, 0.6, 1.7, 0.0]])
SCORES = torch.tensor([0.95, 0.73, 0.88, 0.50])
LABELS = torch.tensor([1, 1, 2, 3])


def test_fixture_overlaps():
    assert _bev_iou(BOXES[0].tolist(), BOXES[1].tolist()) == pytest.approx(3.2 * 1.8 / (2 * 7.2 - 3.2 * 1.8))
    assert 0.01 < _bev_iou(BOXES[0].tolist(), BOXES[2].tolist()) < 0.5


def test_per_class_keeps_other_classes_and_suppresses_within_a_class(cpu):
    sel, sc = model_nms_utils.per_class_nms(SCORES, BOXES, LABELS, _nms_cfg(0.01))
    assert sel.tolist() == [0, 2, 3]                       # descending score over all classes
    assert torch.equal(sc, SCORES[sel])
    agn, _ = model_nms_utils.class_agnostic_nms(SCORES, BOXES, _nms_cfg(0.01))
    assert sorted(agn.tolist()) == [0, 3]                  # the Pedestrian goes under class-agnostic 0.01


def test_per_class_equals_class_agnostic_without_cross_class_overlap_above_the_threshold(cpu):
    sel, _ = model_nms_utils.per_class_nms(SCORES, BOXES, LABELS, _nms_cfg(0.5))
    agn, _ = model_nms_utils.class_agnostic_nms(SCORES, BOXES, _nms_cfg(0.5))
    assert sel.tolist() == agn.tolist() == [0, 2, 3]


def test_per_class_empty_and_post_maxsize_per_label(cpu):
    sel, sc = model_nms_utils.per_class_nms(SCORES[:0], BOXES[:0], LABELS[:0], _nms_cfg(0.01))
    assert sel.numel() == 0 and sc.numel() == 0
    far = torch.tensor([[10.0 * i, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0] for i in range(4)])
    cfg = _nms_cfg(0.01)
    cfg.NMS_POST_MAXSIZE = 1
    sel, _ = model_nms_utils.per_class_nms(torch.tensor([0.9, 0.8, 0.7, 0.6]), far, torch.tensor([1, 1, 2, 2]), cfg)
    assert sel.tolist() == [0, 2]


def _head_with_pp(per_class, thresh):
    head = _head()
    head.feature_map_stride = STRIDE
    head.class_id_mapping_each_head = [torch.tensor([0, 1, 2])]
    pp = {'SCORE_THRESH': 0.0001, 'POST_CENTER_LIMIT_RANGE': list(RANGE), 'MAX_OBJ_PER_SAMPLE': 20,
          'NMS_CONFIG': _nms_cfg(thresh)}
    if per_class is not None:
        pp['PER_CLASS_NMS'] = per_class
    head.model_cfg.POST_PROCESSING = EasyDict(pp)
    return head


def _pred():
    """Peaks at the BOXES centres (pixel corners, so the decoded centres are exact), yaw 0."""
    hm = torch.full((1, 3, *FMAP), -12.0)                  # sigmoid 6e-6, under SCORE_THRESH
    dim = torch.zeros(1, 3, *FMAP)
    for b, s, lab in zip(BOXES.tolist(), SCORES.tolist(), LABELS.tolist()):
        r, c = _pix(b[0], b[1])
        hm[0, lab - 1, r, c] = math.log(s / (1 - s))
        dim[0, :, r, c] = torch.tensor([math.log(v) for v in b[3:6]])
    rot = torch.zeros(1, 2, *FMAP)
    rot[:, 0] = 1.0
    return [{'hm': hm, 'center': torch.zeros(1, 2, *FMAP), 'center_z': torch.zeros(1, 1, *FMAP), 'dim': dim,
             'rot': rot}]


def _decoded(per_class, thresh):
    out = _head_with_pp(per_class, thresh).generate_predicted_boxes(1, _pred())[0]
    return sorted((int(l), round(float(s), 2)) for l, s in zip(out['pred_labels'], out['pred_scores']))


def test_head_absent_key_is_class_agnostic(cpu):
    assert _decoded(None, 0.01) == [(1, 0.95), (3, 0.5)]
    assert _decoded(False, 0.01) == [(1, 0.95), (3, 0.5)]


def test_head_per_class_nms_keeps_the_pedestrian_beside_the_car(cpu):
    assert _decoded(True, 0.01) == [(1, 0.95), (2, 0.88), (3, 0.5)]
    assert _decoded(True, 0.5) == _decoded(None, 0.5) == [(1, 0.95), (2, 0.88), (3, 0.5)]


# --- the item 131 (i) config: item 126's N->K row with the released per-class NMS 0.01, nothing else -----------------
import os  # noqa: E402

from pcdet.config import cfg_from_yaml_file  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = 'cfgs/da-ieee-access/item51/centerpoint-st3dpp-adabnstart-nuscenes2kitti.yaml'
PCNMS = 'cfgs/da-ieee-access/item131/centerpoint-st3dpp-adabnstart-pcnms-nuscenes2kitti.yaml'


def _load(path):
    old = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return cfg_from_yaml_file(path, EasyDict())
    finally:
        os.chdir(old)


def _flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def test_pcnms_config_differs_from_item126_only_in_the_two_nms_keys():
    base, new = _flatten(_load(BASE)), _flatten(_load(PCNMS))
    for k in ('EXP_GROUP_PATH', '_BASE_CONFIG_'):      # bookkeeping: the group path and the parent's name
        base.pop(k, None), new.pop(k, None)
    diff = {k for k in set(base) | set(new) if base.get(k, '<absent>') != new.get(k, '<absent>')}
    assert diff == {'MODEL.DENSE_HEAD.POST_PROCESSING.PER_CLASS_NMS',
                    'MODEL.DENSE_HEAD.POST_PROCESSING.NMS_CONFIG.NMS_THRESH'}
    assert new['MODEL.DENSE_HEAD.POST_PROCESSING.PER_CLASS_NMS'] is True
    assert new['MODEL.DENSE_HEAD.POST_PROCESSING.NMS_CONFIG.NMS_THRESH'] == 0.01
    assert base['MODEL.DENSE_HEAD.POST_PROCESSING.NMS_CONFIG.NMS_THRESH'] == 0.5
    assert new['MODEL.DENSE_HEAD.POST_PROCESSING.NMS_CONFIG.NMS_TYPE'] == 'nms_gpu'


# --- analysis/item131_nms_check.py: same-class overlapping pairs in a result.pkl -------------------------------------
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
sys.path.insert(0, str(ROOT / 'tools'))
import item131_nms_check as nmscheck  # noqa: E402


def _iou_np(a, b):
    return [[_bev_iou(x.tolist(), y.tolist()) for y in b] for x in a]


def test_nms_check_counts_same_class_pairs_only():
    names = ['Car', 'Car', 'Pedestrian', 'Cyclist']
    got = nmscheck.same_class_pairs(BOXES.numpy(), names, _iou_np, 0.01)
    assert got == {'Car': 1, 'Pedestrian': 0, 'Cyclist': 0}        # the Car / Pedestrian overlap is not counted
    n, per_frame, pairs, hit = nmscheck.summarize([(BOXES.numpy(), names), (BOXES.numpy()[:0], [])], _iou_np, 0.01)
    assert n == 2 and per_frame == 2.0 and pairs['Car'] == 0.5 and hit['Car'] == 1
    assert nmscheck.same_class_pairs(BOXES.numpy(), names, _iou_np, 0.7) == {'Car': 0, 'Pedestrian': 0, 'Cyclist': 0}
