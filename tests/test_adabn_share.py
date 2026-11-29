"""Empty-BEV-cell shares and share-mixed AdaBN (pcdet/utils/adabn_share.py; experiments_md T05 §5 item 75).

Pins: share='own' reproduces adabn_utils.reestimate_bn (the identity setting, bug-prevention rule 8); a fixed share gives
each BatchNorm2d the mixture of the empty and occupied cells' moments at that share, its other BatchNorm layers re-estimated
as usual; occupancy follows the 2D backbone's input and rescales to the upsampled map; the model is restored; a batch
without empty or without occupied cells raises; measure_shares counts the empty share per map size and per ring.
"""
import pytest
import torch

from pcdet.utils import adabn_share, adabn_utils

PCR = [-8.0, -8.0, -2.0, 8.0, 8.0, 4.0]


class BB2D(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 3, 3, padding=1, bias=False)
        self.bn_a = torch.nn.BatchNorm2d(3, momentum=0.01)
        self.up = torch.nn.ConvTranspose2d(3, 3, 2, stride=2, bias=False)
        self.bn_b = torch.nn.BatchNorm2d(3, momentum=0.01)

    def forward(self, batch):
        y = torch.relu(self.bn_a(self.conv(batch['spatial_features'])))
        return self.bn_b(self.up(y))


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 4)
        self.bn1 = torch.nn.BatchNorm1d(4, momentum=0.01)        # the sparse layers' kind: re-estimated as usual
        self.backbone_2d = BB2D()

    def forward(self, batch):
        v = self.bn1(self.lin(batch['v']))
        batch['spatial_features'] = batch['x'] * batch['occ'][:, None].float() + v.mean() * 0.0
        return self.backbone_2d(batch).mean((1, 2, 3)) + v.mean()


def _model():
    torch.manual_seed(0)
    return Toy().eval()


def _batch(g, b=4, h=8, w=8, p=0.3, shift=3.0):
    occ = torch.rand(b, h, w, generator=g) < p
    occ[:, 0, 0], occ[:, -1, -1] = True, False                      # both classes in every frame
    return {'x': torch.randn(b, 2, h, w, generator=g) * 2.0 + shift, 'occ': occ, 'v': torch.randn(6, 3, generator=g)}


def _loader(n=10, **kw):
    g = torch.Generator().manual_seed(1)
    return [_batch(g, **kw) for _ in range(n)]


def test_own_share_reproduces_plain_adabn():
    a, b = _model(), _model()
    adabn_utils.reestimate_bn(a, _loader(), to_gpu=False)
    _, diag = adabn_share.reestimate_bn_share(b, _loader(), 'own', to_gpu=False)
    for (na, ma), (nb, mb) in zip(adabn_utils.bn_layers(a), adabn_utils.bn_layers(b)):
        assert na == nb
        assert torch.allclose(ma.running_mean, mb.running_mean, atol=1e-5), na
        assert torch.allclose(ma.running_var, mb.running_var, atol=1e-5), na
    x = _loader(1)[0]
    assert torch.allclose(a(dict(x)), b(dict(x)), atol=1e-5)
    assert set(diag) == {'backbone_2d.bn_a', 'backbone_2d.bn_b'}
    assert diag['backbone_2d.bn_a']['map'] == [8, 8] and diag['backbone_2d.bn_b']['map'] == [16, 16]
    assert diag['backbone_2d.bn_a']['own_share'] == pytest.approx(diag['backbone_2d.bn_b']['own_share'])  # nearest x2


def test_a_fixed_share_mixes_the_two_classes_moments():
    m = _model()
    batch = _loader(1)[0]
    e = 0.9
    x_in = {}
    m.backbone_2d.bn_a.register_forward_pre_hook(lambda mod, a: x_in.__setitem__('a', a[0].clone()))
    adabn_share.reestimate_bn_share(m, [dict(batch)], {(8, 8): e, (16, 16): e}, to_gpu=False)
    x = x_in['a']                                                  # bn_a's input in the statistics pass
    o = batch['occ'].reshape(-1)
    xt = x.transpose(0, 1).reshape(3, -1)
    mean = e * xt[:, ~o].mean(1) + (1 - e) * xt[:, o].mean(1)
    d = xt - mean[:, None]
    var = e * (d[:, ~o] ** 2).mean(1) + (1 - e) * (d[:, o] ** 2).mean(1)
    k = xt.shape[1]
    assert torch.allclose(m.backbone_2d.bn_a.running_mean, mean, atol=1e-5)
    assert torch.allclose(m.backbone_2d.bn_a.running_var, var * k / (k - 1), atol=1e-4)
    plain = xt.mean(1)
    assert not torch.allclose(m.backbone_2d.bn_a.running_mean, plain, atol=1e-3)   # the share moved it
    ref = _model()                                                 # the BatchNorm1d is plain AdaBN either way
    adabn_utils.reestimate_bn(ref, [dict(batch)], to_gpu=False)
    assert torch.allclose(m.bn1.running_mean, ref.bn1.running_mean, atol=1e-6)


def test_the_model_is_restored_and_degenerate_batches_raise():
    m = _model()
    w0 = {k: v.clone() for k, v in m.state_dict().items() if 'running' not in k and 'num_batches' not in k}
    adabn_share.reestimate_bn_share(m, _loader(2), 'own', to_gpu=False)
    assert not m.training and m.backbone_2d.bn_a.momentum == 0.01 and 'forward' not in m.backbone_2d.bn_a.__dict__
    assert not m.backbone_2d._forward_pre_hooks
    assert all(torch.equal(m.state_dict()[k], v) for k, v in w0.items())
    full = _loader(1)[0]; full['occ'][:] = True
    with pytest.raises(ValueError):
        adabn_share.reestimate_bn_share(_model(), [full], 'own', to_gpu=False)


def test_resize():
    o = torch.zeros(1, 4, 4, dtype=torch.bool); o[0, 1, 2] = True
    up = adabn_share.resize(o, 8, 8)
    assert up.shape == (1, 8, 8) and up[0, 2:4, 4:6].all() and int(up.sum()) == 4
    down = adabn_share.resize(o, 2, 2)
    assert down.tolist() == [[[False, True], [False, False]]]
    with pytest.raises(ValueError):
        adabn_share.resize(o, 6, 6)


def test_measure_shares_per_map_size_and_ring():
    m = _model()
    g = torch.Generator().manual_seed(3)
    batches = [_batch(g, b=3, h=16, w=16, p=0.25) for _ in range(4)]
    out = adabn_share.measure_shares(m, [dict(b) for b in batches], [(16, 16), (32, 32)], PCR, [(0.0, 4.0), (4.0, 8.0)],
                                     to_gpu=False)
    occ = torch.cat([b['occ'] for b in batches])
    want = float(1.0 - occ.float().mean())
    assert out['resolutions']['16x16']['mean'] == pytest.approx(want) and out['resolutions']['16x16']['frames'] == 12
    assert out['resolutions']['32x32']['mean'] == pytest.approx(want)
    rm = adabn_share.ring_masks(16, 16, PCR, [(0.0, 4.0)])[(0.0, 4.0)]
    assert out['rings']['0-4']['mean'] == pytest.approx(float(1.0 - occ[:, rm].float().mean()))
    assert out['input_resolution'] == [16, 16]
    assert not m.backbone_2d._forward_pre_hooks
