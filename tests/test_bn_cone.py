"""MODEL.BN_CONE (pcdet/models/model_utils/bn_cone.py; experiments_md 20261003_05 §5 item 80). Run from the repo root in the
container."""
import os
import sys
from pathlib import Path

import pytest
import torch
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(TOOLS))
import _init_path  # noqa: F401,E402
from pcdet.models.model_utils import bn_cone  # noqa: E402
from pcdet.models.model_utils.norm_swap import _Cone, cone_mask  # noqa: E402

PCR = [-75.2, -75.2, -2.0, 75.2, 75.2, 4.0]


def pair(c=8, momentum=0.1):
    torch.manual_seed(0)
    ref = torch.nn.BatchNorm2d(c, momentum=momentum)
    with torch.no_grad():
        ref.weight.uniform_(0.5, 1.5); ref.bias.uniform_(-0.5, 0.5)
    cone = _Cone()
    new = bn_cone.ConeBatchNorm2d(c, cone, momentum=momentum)
    new.load_state_dict(ref.state_dict())
    return ref, new, cone


def params(b, fov=60.0, heading=0.0):
    return torch.tensor([[fov, heading] + PCR] * b, dtype=torch.float64)


def test_a_cone_over_every_cell_equals_batchnorm():
    ref, new, cone = pair()
    cone.params = params(3, fov=0.0)                           # fov 0: no cone, every cell weighted
    x = torch.randn(3, 8, 12, 12, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    for _ in range(3):
        cone.cache = {}
        y1, y2 = ref(x), new(x2)
    assert torch.allclose(y1, y2, atol=1e-5)
    assert torch.allclose(ref.running_mean, new.running_mean, atol=1e-6)
    assert torch.allclose(ref.running_var, new.running_var, atol=1e-5)
    assert int(ref.num_batches_tracked) == int(new.num_batches_tracked) == 3
    y1.sum().backward(); y2.sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-4) and torch.allclose(ref.weight.grad, new.weight.grad, atol=1e-4)


def test_cone_statistics_and_every_cell_normalized_with_them():
    _, new, cone = pair(momentum=None)
    b, h, w = 2, 16, 16
    cone.params = params(b, heading=0.0)
    cone.params[1, 1] = 90.0                                   # frame 1 rotated by the augmentor
    x = torch.randn(b, 8, h, w) * 3 + 1
    y = new(x)
    m = torch.stack([cone_mask(h, w, PCR, 60.0, 0.0), cone_mask(h, w, PCR, 60.0, 90.0)])     # (b, h, w)
    sel = x.permute(1, 0, 2, 3)[:, m]                          # (C, cells in the cones)
    mean, var = sel.mean(1), sel.var(1, unbiased=False)
    want = (x - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + new.eps)
    want = want * new.weight[None, :, None, None] + new.bias[None, :, None, None]
    assert torch.allclose(y, want, atol=1e-4)                  # cells outside the cones too
    n = sel.shape[1]
    assert torch.allclose(new.running_mean, mean, atol=1e-5)  # momentum None, one batch: the batch statistics
    assert torch.allclose(new.running_var, var * n / (n - 1), atol=1e-4)


def test_eval_and_no_cone_are_plain_batchnorm():
    ref, new, cone = pair()
    x = torch.randn(2, 8, 10, 10)
    cone.params = None                                         # a batch without norm_cone (e.g. a 360-degree target)
    assert torch.allclose(ref(x), new(x), atol=1e-5)           # train mode: plain BN
    ref.eval(); new.eval()
    cone.params = params(2)
    assert torch.allclose(ref(x), new(x), atol=1e-6)           # eval: running statistics, every cell


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)
        self.bn2 = torch.nn.BatchNorm2d(8)
        self.bn1 = torch.nn.BatchNorm1d(8)

    def forward(self, batch):
        x = batch['x'] if isinstance(batch, dict) else batch
        y = self.bn2(self.conv(x))
        return self.bn1(y.mean((2, 3)))


def test_install_replaces_only_batchnorm2d_and_guards_the_training_dataset():
    m = _Tiny()
    keys = set(m.state_dict())
    assert bn_cone.install_bn_cone(m, EasyDict(training=False, dataset_cfg=EasyDict())) == 1
    assert type(m.bn2) is bn_cone.ConeBatchNorm2d and type(m.bn1) is torch.nn.BatchNorm1d
    assert set(m.state_dict()) == keys and isinstance(m.bn2, torch.nn.BatchNorm2d)
    with pytest.raises(ValueError):
        bn_cone.install_bn_cone(_Tiny(), EasyDict(training=True, dataset_cfg=EasyDict()))
    assert bn_cone.install_bn_cone(_Tiny(), EasyDict(training=True, dataset_cfg=EasyDict(NORM_STATS_CONE=True))) == 1


def test_the_pre_hook_reads_norm_cone_from_the_batch():
    torch.manual_seed(2)
    a, b = _Tiny(), _Tiny()
    b.load_state_dict(a.state_dict())
    bn_cone.install_bn_cone(a); bn_cone.install_bn_cone(b)
    a.train(); b.train()
    x = torch.randn(2, 3, 16, 16) + 0.5
    a({'x': x, 'norm_cone': params(2).numpy()})                # the cone: statistics over its cells
    b({'x': x})                                                # no norm_cone: every cell
    h = torch.nn.functional.conv2d(x, a.conv.weight, a.conv.bias, padding=1)
    m = cone_mask(16, 16, PCR, 60.0, 0.0)
    want = h.permute(1, 0, 2, 3)[:, torch.stack([m, m])].mean(1)
    assert torch.allclose(a.bn2.running_mean, 0.1 * want, atol=1e-5)          # momentum 0.1 from 0
    assert torch.allclose(b.bn2.running_mean, 0.1 * h.mean((0, 2, 3)), atol=1e-5)


def test_adabn_tools_run_unchanged_on_cone_layers():
    from pcdet.utils import adabn_masked, adabn_utils
    torch.manual_seed(1)
    base = _Tiny()
    cone_m = _Tiny(); cone_m.load_state_dict(base.state_dict()); bn_cone.install_bn_cone(cone_m)
    data = [torch.randn(4, 3, 16, 16) for _ in range(3)]
    for f in (lambda mdl: adabn_utils.reestimate_bn(mdl, data, None, to_gpu=False),
              lambda mdl: adabn_masked.reestimate_bn_bev_masked(
                  mdl, data, adabn_masked.cone_mask_fn(PCR, 60.0, 0.0), None, to_gpu=False)):
        a, b = _Tiny(), _Tiny()
        a.load_state_dict(base.state_dict()); b.load_state_dict(base.state_dict()); bn_cone.install_bn_cone(b)
        f(a); f(b)
        for k in ('bn2.running_mean', 'bn2.running_var', 'bn1.running_mean'):
            assert torch.allclose(a.state_dict()[k], b.state_dict()[k], atol=1e-5), k


def test_sync_bn_refused_and_config_twin():
    from pcdet.utils.norm_flags import sync_bn_conflicts
    assert any('BN_CONE' in s for s in sync_bn_conflicts(EasyDict(MODEL=EasyDict(BN_CONE=True))))
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd(); os.chdir(TOOLS)
    try:
        base = cfg_from_yaml_file('cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml', EasyDict())
        c = cfg_from_yaml_file('cfgs/da-ieee-access-analysis/item80/centerpoint-item80-flash2spin-bncone.yaml', EasyDict())
    finally:
        os.chdir(cwd)
    mc = dict(c.MODEL); assert mc.pop('BN_CONE') is True and mc == dict(base.MODEL)
    dc, db = dict(c.DATA_CONFIG), dict(base.DATA_CONFIG)
    for d in (dc, db):
        d.pop('_BASE_CONFIG_', None)                           # merge bookkeeping, not a dataset setting
    assert dc.pop('NORM_STATS_CONE') is True and dc == db
    assert c.DATA_CONFIG_TAR == base.DATA_CONFIG_TAR and c.OPTIMIZATION == base.OPTIMIZATION
