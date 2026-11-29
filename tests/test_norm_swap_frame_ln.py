"""frame-LN = GroupNorm with one group (`NORM_SWAP: {TYPE: group, MAX_GROUPS: 1}`; experiments_md 20261003_05 §5 item 74c, user
2026-11-29 「1で、74bのGNコーン版の次に」): per frame, statistics over every channel of every active voxel (sparse layers), of
every BEV cell (dense layers), or of the cone's cells (flash, CONE_STATS). Wu & He's LN (ECCV 2018, GN with G = 1), not item
68's per-element LN. CPU only; run from the repo root."""
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'tools'))
from pcdet.models.model_utils import norm_swap as ns  # noqa: E402

PCR = [-75.2, -75.2, -2.0, 75.2, 75.2, 4.0]


def _rows(batch_idx):
    r = ns._Rows()
    b = torch.as_tensor(batch_idx, dtype=torch.int32)
    r.last = torch.stack([b, torch.zeros_like(b), torch.zeros_like(b), torch.arange(len(b), dtype=torch.int32)], 1)
    return r


def _affine(m, C):
    with torch.no_grad():
        m.weight.copy_(torch.linspace(0.5, 1.5, C, dtype=torch.float64))
        m.bias.copy_(torch.linspace(-1, 1, C, dtype=torch.float64))
    return m


def test_sparse_frame_ln_normalizes_each_frame_over_all_its_voxels_and_channels():
    torch.manual_seed(0)
    b = torch.tensor([0] * 7 + [1] * 3 + [2] * 11)
    x = torch.randn(len(b), 16, dtype=torch.float64) * 3 + b[:, None].double() * 5     # frames differ in scale
    m = _affine(ns.SparseGroupNorm(1, 16, _rows(b), eps=1e-3).double(), 16)
    y = m(x)
    for f in range(3):
        v = x[b == f]
        ref = (v - v.mean()) / torch.sqrt(v.var(unbiased=False) + 1e-3) * m.weight + m.bias
        assert torch.allclose(y[b == f], ref, atol=1e-10)
    x2 = x.clone(); x2[b == 2] += 100.0                                                 # another frame moves:
    assert torch.allclose(m(x2)[b != 2], y[b != 2], atol=1e-10)                        # frames never mix


def test_dense_frame_ln_is_layer_norm_over_c_h_w_and_the_cone_variant_masks_cells():
    torch.manual_seed(1)
    x = torch.randn(2, 8, 20, 20, dtype=torch.float64) * 2 + 1
    g = _affine(torch.nn.GroupNorm(1, 8, eps=1e-3).double(), 8)
    v = x.reshape(2, -1)
    ref = ((x - v.mean(1)[:, None, None, None]) / torch.sqrt(v.var(1, unbiased=False)[:, None, None, None] + 1e-3)
           * g.weight[:, None, None] + g.bias[:, None, None])
    assert torch.allclose(g(x), ref, atol=1e-10)
    cone = ns._Cone()
    params = torch.tensor([[60.0, 30.0] + PCR, [60.0, -120.0] + PCR], dtype=torch.float64)
    cone.pre_hook(None, ({'norm_cone': params},))
    c = _affine(ns.ConeGroupNorm(1, 8, cone, eps=1e-3).double(), 8)
    y = c(x)
    for i in range(2):
        mask = ns.cone_mask(20, 20, PCR, 60.0, float(params[i, 1]))
        vv = x[i][:, mask]                                                              # every channel, cone cells
        r = (x[i] - vv.mean()) / torch.sqrt(vv.var(unbiased=False) + 1e-3) * c.weight[:, None, None] + c.bias[:, None, None]
        assert torch.allclose(y[i], r, atol=1e-10)


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.BatchNorm1d(16, eps=1e-3))
        self.b = torch.nn.Sequential(torch.nn.Conv2d(3, 64, 1), torch.nn.BatchNorm2d(64, eps=1e-3))

    def forward(self, batch_dict):
        return self.b(batch_dict['x'])


@pytest.mark.parametrize('cone', [False, True])
def test_installer_max_groups_1_gives_one_group_everywhere(cone):
    pytest.importorskip('spconv.pytorch')
    t = _Toy()
    cfg = {'TYPE': 'group', 'MAX_GROUPS': 1}
    if cone:
        cfg['CONE_STATS'] = True
    assert ns.install_norm_swap(t, cfg) == 2
    assert isinstance(t.a[1], ns.SparseGroupNorm) and t.a[1].num_groups == 1
    assert isinstance(t.b[1], ns.ConeGroupNorm if cone else torch.nn.GroupNorm) and t.b[1].num_groups == 1
    assert t.b[1].eps == 1e-3
