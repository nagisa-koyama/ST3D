"""Cone statistics for limited-field-of-view frames (pcdet/datasets/norm_cone.py, `NORM_STATS_CONE`; norm_swap.py
`NORM_SWAP.CONE_STATS`; experiments_md 20261003_05 §5 item 74b, user decision 2026-11-29 ~11:10 JST). CPU only; run from the
repo root."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from easydict import EasyDict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'tools'))
from pcdet.datasets import norm_cone as nc  # noqa: E402
from pcdet.models.model_utils import norm_swap as ns  # noqa: E402

PCR = [-75.2, -75.2, -2.0, 75.2, 75.2, 4.0]


def _in_cone(x, y, fov, heading):
    a = -math.radians(heading)
    xr, yr = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    return abs(math.atan2(yr, xr)) < math.radians(fov) / 2 and xr > 0


# ---- the mask -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('h,w,fov,heading', [(188, 188, 60.0, 0.0), (376, 376, 60.0, 37.0), (47, 61, 90.0, 180.0),
                                            (188, 188, 60.0, -135.0)])
def test_cone_mask_equals_item45s_bev_cone_mask(h, w, fov, heading):
    from pcdet.utils import adabn_masked
    assert torch.equal(ns.cone_mask(h, w, PCR, fov, heading), adabn_masked.bev_cone_mask(h, w, PCR, fov, heading))


@pytest.mark.parametrize('heading', [0.0, 30.0, 90.0, 180.0, -100.0])
def test_cone_axis_is_counter_clockwise_heading(heading):
    m = ns.cone_mask(376, 376, PCR, 60.0, heading)
    x, y = 40 * math.cos(math.radians(heading)), 40 * math.sin(math.radians(heading))
    j = int((x - PCR[0]) / (PCR[3] - PCR[0]) * 376); i = int((y - PCR[1]) / (PCR[4] - PCR[1]) * 376)
    assert bool(m[i, j])
    xo, yo = -x, -y                                                       # opposite direction: outside
    jo = int((xo - PCR[0]) / (PCR[3] - PCR[0]) * 376); io = int((yo - PCR[1]) / (PCR[4] - PCR[1]) * 376)
    assert not bool(m[io, jo])
    assert abs(float(m.double().mean()) - 60.0 / 360.0) < 0.03           # about a sixth of the map


# ---- ConeGroupNorm --------------------------------------------------------------------------------------------------

def _cgn(G, C, params, eps=1e-3):
    cone = ns._Cone()
    cone.pre_hook(None, ({'norm_cone': params},) if params is not None else ({},))
    m = ns.ConeGroupNorm(G, C, cone, eps=eps).double()
    with torch.no_grad():
        m.weight.copy_(torch.linspace(0.5, 1.5, C, dtype=torch.float64))
        m.bias.copy_(torch.linspace(-1, 1, C, dtype=torch.float64))
    return m, cone


def _params(rows):
    return torch.tensor([[f, h] + PCR for f, h in rows], dtype=torch.float64)


def test_without_a_cone_it_is_torch_group_norm():
    torch.manual_seed(0)
    x = torch.randn(3, 64, 9, 11, dtype=torch.float64) * 2 + 1
    m, _ = _cgn(32, 64, None)
    m.eval()                                                             # evaluation on a 360 deg target
    ref = torch.nn.GroupNorm(32, 64, eps=1e-3).double()
    ref.load_state_dict(m.state_dict())
    assert torch.allclose(m(x), ref(x), atol=1e-12)
    m.train()                                                            # training without norm_cone: refused
    with pytest.raises(RuntimeError, match='NORM_STATS_CONE'):
        m(x)
    assert set(m.state_dict()) == set(torch.nn.GroupNorm(32, 64).state_dict())
    m0, _ = _cgn(32, 64, _params([(0.0, 0.0)] * 3))                     # fov 0 on every frame: no cone either
    m0.load_state_dict(m.state_dict())
    assert torch.allclose(m0(x), ref(x), atol=1e-10)


def test_masked_statistics_per_frame_and_frames_never_mix():
    torch.manual_seed(1)
    B, C, G, H, W = 3, 16, 4, 20, 20
    x = torch.randn(B, C, H, W, dtype=torch.float64) * 3 + torch.arange(B, dtype=torch.float64)[:, None, None, None]
    params = _params([(60.0, 0.0), (0.0, 0.0), (90.0, 135.0)])
    m, _ = _cgn(G, C, params)
    y = m(x)
    for b in range(B):
        mask = ns.cone_mask(H, W, PCR, float(params[b, 0]), float(params[b, 1])) if params[b, 0] > 0 \
            else torch.ones(H, W, dtype=torch.bool)
        for g in range(G):
            sl = slice(g * C // G, (g + 1) * C // G)
            v = x[b, sl][:, mask]
            mu, var = v.mean(), v.var(unbiased=False)
            ref = (x[b, sl] - mu) / torch.sqrt(var + 1e-3) * m.weight[sl, None, None] + m.bias[sl, None, None]
            assert torch.allclose(y[b, sl], ref, atol=1e-10)
    ref1 = torch.nn.GroupNorm(G, C, eps=1e-3).double(); ref1.load_state_dict(m.state_dict())
    assert torch.allclose(y[1:2], ref1(x[1:2]), atol=1e-10)              # the cone-less frame is plain GroupNorm


def test_cells_outside_the_cone_do_not_move_the_statistics():
    torch.manual_seed(2)
    x = torch.randn(1, 8, 30, 30, dtype=torch.float64)
    params = _params([(60.0, 20.0)])
    m, _ = _cgn(2, 8, params)
    mask = ns.cone_mask(30, 30, PCR, 60.0, 20.0)
    x2 = x.clone(); x2[:, :, ~mask] = 1e3                                # only outside cells change
    assert torch.allclose(m(x)[:, :, mask], m(x2)[:, :, mask], atol=1e-10)


def test_first_forward_with_cones_reports_headings_and_shares(capsys):
    m, _ = _cgn(4, 8, _params([(60.0, 0.0), (60.0, 135.0)]))
    m(torch.randn(2, 8, 40, 40, dtype=torch.float64))
    m(torch.randn(2, 8, 20, 20, dtype=torch.float64))
    m(torch.randn(2, 8, 10, 10, dtype=torch.float64))                   # a third map size: not printed
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith('norm_cone:')]
    assert len(lines) == 2 and lines[0].startswith('norm_cone: 40x40 map, 2 frames, headings [0.0, 135.0]')
    share = float(ns.cone_mask(40, 40, PCR, 60.0, 0.0).double().mean())
    assert ('%s' % round(share, 4)) in lines[0]


def test_gradients_flow_and_an_empty_cone_raises():
    x = torch.randn(2, 8, 12, 12, dtype=torch.float64, requires_grad=True)
    m, _ = _cgn(4, 8, _params([(60.0, 0.0), (60.0, 90.0)]))
    m(x).square().sum().backward()
    assert torch.isfinite(x.grad).all() and m.weight.grad is not None
    m, _ = _cgn(4, 8, _params([(1e-4, 10.0)]))                          # no 4x4 cell centre lies at 10 deg
    with pytest.raises(ValueError):
        m(torch.randn(1, 8, 4, 4, dtype=torch.float64))
    m, _ = _cgn(4, 8, _params([(60.0, 0.0)] * 2))
    with pytest.raises(RuntimeError):                                    # norm_cone of 2 frames, batch of 3
        m(torch.randn(3, 8, 4, 4, dtype=torch.float64))


class _Det(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.BatchNorm1d(16, eps=1e-3))
        self.b = torch.nn.Sequential(torch.nn.Conv2d(3, 64, 1), torch.nn.BatchNorm2d(64, eps=1e-3))

    def forward(self, batch_dict):
        return self.b(batch_dict['x'])


def test_installer_cone_stats_is_opt_in():
    pytest.importorskip('spconv.pytorch')
    plain = _Det(); ns.install_norm_swap(plain, {'TYPE': 'group', 'MAX_GROUPS': 32})
    assert type(plain.b[1]) is torch.nn.GroupNorm and not hasattr(plain, '_norm_cone_hook')   # item 68 unchanged
    det = _Det(); n = ns.install_norm_swap(det, {'TYPE': 'group', 'MAX_GROUPS': 32, 'CONE_STATS': True})
    assert n == 2 and isinstance(det.b[1], ns.ConeGroupNorm) and isinstance(det.a[1], ns.SparseGroupNorm)
    assert set(det.state_dict()) == set(plain.state_dict())
    det.double(); plain.double(); plain.load_state_dict(det.state_dict())
    det.eval(); plain.eval()
    x = torch.randn(2, 3, 16, 16, dtype=torch.float64)
    assert torch.allclose(det({'x': x}), plain({'x': x}), atol=1e-10)                         # no norm_cone: identical
    y = det({'x': x, 'norm_cone': _params([(60.0, 0.0)] * 2)})                                # the pre-hook sets it
    assert not torch.allclose(y, plain({'x': x}), atol=1e-6)
    assert torch.allclose(det({'x': x}), plain({'x': x}), atol=1e-10)                         # and resets it
    det.train()
    det({'x': x, 'norm_cone': _params([(60.0, 0.0)] * 2)})                                    # training with cones runs
    with pytest.raises(RuntimeError, match='NORM_STATS_CONE'):                                # and without them stops
        det({'x': x})
    with pytest.raises(ValueError):
        ns.install_norm_swap(_Det(), {'TYPE': 'layer', 'CONE_STATS': True})


# ---- the dataset side -----------------------------------------------------------------------------------------------

def _cfg(**kw):
    c = EasyDict(dict(NORM_STATS_CONE=True, EVAL_FOV_DEGREE=60.0, EVAL_FOV_HEADING=0.0, DATA_AUGMENTOR=dict(
        DISABLE_AUG_LIST=['normalize_object_size'],
        AUG_CONFIG_LIST=[dict(NAME='random_world_flip', ALONG_AXIS_LIST=['x', 'y']),
                         dict(NAME='random_world_rotation', WORLD_ROT_ANGLE=[-0.78539816, 0.78539816]),
                         dict(NAME='random_world_scaling', WORLD_SCALE_RANGE=[0.95, 1.05]),
                         dict(NAME='normalize_object_size', SIZE_RES=[0, 0, 0])])))
    c.update(kw)
    return c


def test_cone_of_is_opt_in_and_refuses_what_it_cannot_track():
    assert nc.cone_of(EasyDict(EVAL_FOV_DEGREE=60.0)) is None
    assert nc.cone_of(_cfg()) == (60.0, 0.0)
    with pytest.raises(ValueError):
        nc.cone_of(_cfg(EVAL_FOV_DEGREE=None))
    bad = _cfg(); bad.DATA_AUGMENTOR.AUG_CONFIG_LIST.append(EasyDict(NAME='random_world_translation', NOISE_TRANSLATE_STD=1))
    with pytest.raises(ValueError):
        nc.cone_of(bad)
    off = _cfg(); off.DATA_AUGMENTOR.DISABLE_AUG_LIST.append('random_world_translation')
    off.DATA_AUGMENTOR.AUG_CONFIG_LIST.append(EasyDict(NAME='random_world_translation', NOISE_TRANSLATE_STD=1))
    assert nc.cone_of(off) == (60.0, 0.0)                                # disabled: allowed


def test_probe_round_trip_and_params():
    pts = np.random.RandomState(0).randn(50, 4).astype(np.float32)
    p = nc.add_probe(pts, 30.0)
    assert p.shape == (51, 4) and p[-1, 2] == nc.PROBE_Z
    back, h = nc.pop_probe(p)
    assert np.array_equal(back, pts) and h == pytest.approx(30.0, abs=1e-4)
    with pytest.raises(RuntimeError):
        nc.pop_probe(pts)
    v = nc.params(60.0, -12.5, PCR)
    assert v.dtype == np.float32 and v.tolist() == pytest.approx([60.0, -12.5] + PCR)


def test_the_tracked_cone_follows_the_augmentor_on_every_draw():
    """Points of a forward 60 deg cone, through the real augmentor (flip x / y, rotation, scaling) with the probe: every
    point stays inside the cone the probe reports, and the probe is the only row removed."""
    from pcdet.datasets.augmentor.data_augmentor import DataAugmentor
    cfg = _cfg()
    aug = DataAugmentor(REPO / 'data', cfg.DATA_AUGMENTOR, ['Car'], logger=None)
    rs = np.random.RandomState(3)
    r, a = rs.uniform(2, 70, 400), rs.uniform(-29, 29, 400)
    base = np.stack([r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), rs.uniform(-1, 2, 400), rs.rand(400)], 1)
    headings = []
    for seed in range(200):
        np.random.seed(seed)
        d = dict(points=nc.add_probe(base.astype(np.float32), 0.0),
                 gt_boxes=np.array([[20.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.3]], dtype=np.float32),
                 gt_names=np.array(['Car']), gt_boxes_mask=np.array([True]))
        out = aug.forward(d)
        pts, h = nc.pop_probe(out['points'])
        assert pts.shape[0] == base.shape[0]
        inside = [_in_cone(float(x), float(y), 60.0, h) for x, y in pts[:, :2]]
        assert all(inside), (seed, h, int(np.sum(~np.array(inside))))
        headings.append(h)
    hs = np.array(headings)
    assert (np.abs(hs) < 46).any() and (np.abs(np.abs(hs) - 180) < 46).any()   # both flips along y seen
    assert hs.std() > 20                                                        # rotations spread the axis
