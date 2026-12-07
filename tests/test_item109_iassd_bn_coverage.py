"""Item 109 (experiments_md 20261003_05 §5): test-time full AdaBN on item 98's x4 IA-SSD rows re-estimates the layers
`pcdet.utils.adabn_utils.bn_layers` returns. These tests pin that the set is every BatchNorm of a model, however deeply nested
and whatever its type, and nothing else; that `reestimate_bn` then resets and re-estimates each of them; and that the x4 IA-SSD
built from each item-109 scoring config has 35 such layers (24 BatchNorm2d, 11 BatchNorm1d; the count the 2-GPU smoke 38358
logged when it converted them to SyncBatchNorm) and no other normalisation.
CPU only. Run from the repo root inside the container.
"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: E402,F401  (the repo's pcdet)
from pcdet.utils import adabn_utils  # noqa: E402

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)


class Block(nn.Module):
    """A point-MLP shaped like IA-SSD's: Conv2d + BatchNorm2d inside a Sequential, then Conv1d + BatchNorm1d."""

    def __init__(self, c):
        super().__init__()
        self.mlps = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())])
        self.aggregation_layer = nn.Sequential(nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c), nn.ReLU())

    def forward(self, x):                      # x: (B, C, N, K)
        x = self.mlps[0](x).max(dim=-1)[0]     # (B, C, N)
        return self.aggregation_layer(x)


class Toy(nn.Module):
    """Nested BatchNorm of three types, plus normalisations AdaBN must NOT pick up (no running statistics of a BN)."""

    def __init__(self, c=4, sync=True):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.SA_modules = nn.ModuleList([Block(c), Block(c)])
        self.head = nn.Sequential(nn.Linear(c, c), nn.BatchNorm1d(c), nn.ReLU(), nn.Linear(c, 2))
        if sync:
            self.extra = nn.Sequential(nn.Sequential(nn.SyncBatchNorm(c)))
        self.gn = nn.GroupNorm(2, c)
        self.ln = nn.LayerNorm(c)
        self.inorm = nn.InstanceNorm1d(c, track_running_stats=True)   # has running stats, but is not a BatchNorm

    def forward(self, batch):
        x = batch['x']
        for m in self.backbone.SA_modules:
            x = m(x.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous())
        return self.head(x.mean(dim=-1))


EXPECTED = {'backbone.SA_modules.0.mlps.0.1', 'backbone.SA_modules.0.aggregation_layer.1',
            'backbone.SA_modules.1.mlps.0.1', 'backbone.SA_modules.1.aggregation_layer.1', 'head.1', 'extra.0.0'}


def missed(model, selector):
    """Names of BatchNorm1d / 2d / SyncBatchNorm modules the selector does not return."""
    got = {n for n, _ in selector(model)}
    return sorted(n for n, m in model.named_modules() if isinstance(m, BN_TYPES) and n not in got)


def test_bn_layers_returns_every_nested_batchnorm_and_nothing_else():
    model = Toy()
    got = {n for n, _ in adabn_utils.bn_layers(model)}
    assert got == EXPECTED
    assert missed(model, adabn_utils.bn_layers) == []


@pytest.mark.parametrize('dropped', BN_TYPES)
def test_the_check_fails_on_a_selector_that_misses_one_type(dropped):
    """The check above has teeth: a selector that skips any one of the three types is caught."""
    def broken(model):
        return [(n, m) for n, m in adabn_utils.bn_layers(model) if type(m) is not dropped]
    assert missed(Toy(), broken) != []


def test_reestimate_bn_re_estimates_every_nested_layer_on_cpu():
    torch.manual_seed(0)
    model = Toy(sync=False).eval()             # SyncBatchNorm needs a GPU to run forward; its selection is tested above
    weights = {k: v.clone() for k, v in model.state_dict().items() if not k.endswith(('running_mean', 'running_var',
                                                                                      'num_batches_tracked'))}
    loader = [{'x': torch.randn(3, 4, 16) * 2.0 + 3.0} for _ in range(5)]
    model.inorm.running_mean.fill_(0.5)
    saved = adabn_utils.reestimate_bn(model, loader, to_gpu=False)
    assert set(saved) == EXPECTED - {'extra.0.0'}
    for n, m in adabn_utils.bn_layers(model):
        mu0, var0 = saved[n]
        assert not torch.allclose(m.running_mean, mu0), n          # every layer moved off its saved statistics
        assert not torch.allclose(m.running_var, var0), n
        assert m.momentum == 0.1 and not m.training, n              # restored
    for k, v in model.state_dict().items():
        if k in weights:
            assert torch.equal(v, weights[k]), k                     # no weight touched
    assert torch.all(model.inorm.running_mean == 0.5)               # not a BatchNorm: left alone



def _configs():
    import item109_iassd_bn_count as tool
    return tool, sorted({c for t in tool.TARGETS.values() for _, _, c in t['rows']})


@pytest.fixture(scope='module')
def built(request):
    import os
    tool, configs = _configs()
    here = os.getcwd()
    os.chdir(TOOLS)                             # configs and their _BASE_CONFIG_ paths are relative to tools/
    try:
        return {c: tool.build_cpu(c)[1] for c in configs}
    finally:
        os.chdir(here)


def test_iassd_x4_scoring_configs_have_35_batchnorm_layers_all_returned(built):
    tool, configs = _configs()
    assert len(configs) == 7                    # Waymo 1, KITTI 4, Lyft-40 2
    names = None
    for c in configs:
        cov = tool.coverage(built[c])
        assert cov['returned'] == cov['batchnorm_in_tree'] == 35, c
        assert cov['by_type'] == dict(BatchNorm1d=11, BatchNorm2d=24, other=0), c
        assert cov['by_top'] == dict(backbone_3d=31, point_head=4), c
        assert cov['batchnorm_missed'] == [] and cov['other_norm'] == [] and cov['functional_norm'] == [], c
        layer_names = [n for n, _, _ in cov['layers']]
        assert names is None or layer_names == names, c            # one network on every target
        names = layer_names
    assert 'point_head.box_center_layers.4' in names and 'backbone_3d.SA_modules.1.confidence_layers.1' in names
