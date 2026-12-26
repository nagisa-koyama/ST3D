"""IA-SSD: a background centre's unsupervised size code must never poison the weights (experiments_md 20261003_05 §5 item 164).

Jobs 39792 and 43398 turned NaN in one step with every logged loss finite. The head decodes every centre (exp of the size
codes) and the corner loss selects the positives; the backward of exp multiplies the unselected rows' zero gradient by inf as soon
as one background code passes ln(FLT_MAX) = 88.7. `IASSD_Head.positive_gradient_only` returns the same codes with a zero gradient
on those rows.

  * the real forward (assign_targets stubbed) and the real losses: finite gradients, zero on the background row;
  * without the guard the same input gives NaN (so the test fails on the old code);
  * with no overflow the loss and every gradient equal the unguarded ones exactly;
  * a batch with no positive and an overflowing background box gives a finite zero loss and zero gradients.
"""
import sys
import types
from pathlib import Path

import pytest
import torch
from easydict import EasyDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import _init_path  # noqa: F401,E402

pytest.importorskip('pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils')
from pcdet.models.dense_heads.IASSD_head import IASSD_Head  # noqa: E402
from pcdet.utils import box_coder_utils  # noqa: E402

LABELS = [1, 0, 2, 0, 1, 0, -1, 3]
CFG = EasyDict(LOSS_CONFIG=EasyDict(LOSS_WEIGHTS={'corner_weight': 1.0}, CORNER_LOSS_REGULARIZATION=True,
                                    CENTERNESS_REGULARIZATION=True, IOU3D_REGULARIZATION=False))


def _run(monkeypatch, labels, big=None, row=1, guard=True):
    """The head's own forward in training mode on given codes, then its corner loss; returns (loss, gradient of the codes)."""
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)
    if not guard:
        monkeypatch.setattr(IASSD_Head, 'positive_gradient_only', staticmethod(lambda codes, lab: codes))
    coder = box_coder_utils.PointResidual_BinOri_Coder(angle_bin_num=12, use_mean_size=True,
                                                      mean_size=[[4.63, 1.96, 1.74], [0.73, 0.67, 1.77], [1.70, 0.61, 1.30]])
    n, g = len(labels), torch.Generator().manual_seed(0)
    lab = torch.tensor(labels)
    codes = torch.randn(n, coder.code_size, generator=g) * 0.1
    if big is not None:
        codes[row, 3] = big
    codes.requires_grad_(True)
    cls = torch.randn(n, 3, generator=g)
    gt = torch.rand(int((lab > 0).sum()), 8, generator=g) + 1
    head = types.SimpleNamespace(
        cls_center_layers=lambda x: cls, box_center_layers=lambda x: codes, box_iou3d_layers=None, training=True,
        predict_boxes_when_training=False, model_cfg=CFG, box_coder=coder,
        assign_targets=lambda b: {'center_cls_labels': lab, 'center_gt_box_of_fg_points': gt},
        positive_gradient_only=IASSD_Head.positive_gradient_only)
    head.generate_predicted_boxes = types.MethodType(IASSD_Head.generate_predicted_boxes, head)
    centers = torch.cat([torch.zeros(n, 1), torch.randn(n, 3, generator=g)], dim=1)
    IASSD_Head.forward(head, {'centers_features': None, 'centers': centers, 'ctr_offsets': centers, 'centers_origin': centers,
                              'sa_ins_preds': []})
    loss, _ = IASSD_Head.get_corner_layer_loss(head)
    loss.backward()
    monkeypatch.undo()
    return loss.detach(), codes.grad


@pytest.mark.parametrize('row', [1, 6])     # a background centre and an ignored one
def test_an_overflowing_background_code_leaves_every_gradient_finite(monkeypatch, row):
    loss, grad = _run(monkeypatch, LABELS, big=89.0, row=row)
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    assert grad[row].abs().sum() == 0 and grad[0].abs().sum() > 0


def test_without_the_guard_the_same_batch_is_nan_with_a_finite_loss(monkeypatch):
    loss, grad = _run(monkeypatch, LABELS, big=89.0, guard=False)
    assert torch.isfinite(loss)
    assert torch.isnan(grad[1]).any() and torch.isfinite(grad[0]).all()


@pytest.mark.parametrize('big', [None, 20.0, 80.0])
def test_without_an_overflow_nothing_changes(monkeypatch, big):
    l0, g0 = _run(monkeypatch, LABELS, big=big, guard=False)
    l1, g1 = _run(monkeypatch, LABELS, big=big, guard=True)
    assert torch.equal(l0, l1) and torch.equal(g0, g1)


def test_no_positive_and_an_overflowing_box_give_a_finite_zero(monkeypatch):
    loss, grad = _run(monkeypatch, [0, 0, 0, -1, 0, 0], big=89.0)
    assert float(loss) == 0.0
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() == 0
