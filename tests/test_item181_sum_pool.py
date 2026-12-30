"""Item 181 (experiments_md T05 §5 item 181): IA-SSD's groups pooled by a sum over distinct points, and the count that precedes it."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402
from analysis.item181_group_counts import down, random_centres, window_counts  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.models.backbones_3d.IASSD_backbone import IASSD_Backbone  # noqa: E402
from pcdet.ops.pointnet2.pointnet2_batch_iassd.pointnet2_modules import first_occurrence, sum_distinct_pool  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/'
MAX = A + 'item164/iassd-x4-ringpattern-pb-lyft64.yaml'
SUM = A + 'item181/iassd-x4-sumpool-ringpattern-pb-lyft64.yaml'
EV = {MAX: A + 'item181/iassd-x4-evalonly-on-lyft64-pattern.yaml', SUM: A + 'item181/iassd-x4-sumpool-evalonly-on-lyft64-pattern.yaml'}


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != '_BASE_CONFIG_'}
    return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def load(rel):
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        cfg = EasyDict()
        cfg_from_yaml_file(rel, cfg)
    finally:
        os.chdir(cwd)
    return plain(cfg)


def group(points, nsample):
    """One group as ball_query fills it: the points in order, then repeats of the first one. -> (1, 3, 1, nsample)"""
    p = (points + [points[0]] * nsample)[:nsample]
    return torch.tensor(p, dtype=torch.float32).t()[None, :, None, :]


def test_first_occurrence_drops_the_fill_and_the_budget_copies():
    a, b, c = [0., 0., 0.], [1., 0., 0.], [1., 0., 1.]          # b and c share two coordinates
    assert first_occurrence(group([a, b, c], 8))[0, 0].tolist() == [True] * 3 + [False] * 5
    assert first_occurrence(group([a, b, a, c, b], 8))[0, 0].tolist() == [True, True, False, True] + [False] * 4
    assert first_occurrence(group([a], 4))[0, 0].tolist() == [True, False, False, False]


def test_sum_grows_with_the_points_and_the_max_does_not():
    few, many = [[float(i), 0., 0.] for i in range(3)], [[float(i), 0., 0.] for i in range(9)]
    f = torch.ones(1, 5, 1, 16)
    s = [sum_distinct_pool(f, group(p, 16)) for p in (few, many)]
    assert s[0].shape == (1, 5, 1, 1)
    assert torch.allclose(s[0], torch.full_like(s[0], 3 / 16)) and torch.allclose(s[1], torch.full_like(s[1], 9 / 16))
    assert f.sum(-1).eq(16).all()                               # the plain sum of all entries sees no difference


def test_sum_ignores_the_order_and_passes_the_gradient_once_per_point():
    p = [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]
    x = group(p, 6)
    f = torch.arange(6.).view(1, 1, 1, 6).requires_grad_()
    sum_distinct_pool(f, x).sum().backward()
    assert torch.allclose(f.grad.view(-1), torch.tensor([1, 1, 1, 0, 0, 0.]) / 6)
    g = torch.tensor([5., 7., 9., 5., 5., 5.]).view(1, 1, 1, 6)
    perm = torch.tensor([3, 2, 0, 1, 5, 4])
    assert torch.allclose(sum_distinct_pool(g, x), sum_distinct_pool(g[..., perm], x[..., perm]))


def test_the_key_reaches_every_grouped_layer_and_is_absent_by_default():
    for path, want in ((MAX, 'max_pool'), (SUM, 'sum_distinct')):
        sa = EasyDict(load(path)['MODEL']['BACKBONE_3D'])
        bb = IASSD_Backbone(sa, num_class=3, input_channels=3)
        mods = [m for k, m in enumerate(bb.SA_modules) if bb.layer_types[k] == 'SA_Layer']
        assert [m.pool_method for m in mods] == [want] * 5 and sum(len(m.groupers) > 0 for m in mods) == 4
        n = sum(p.numel() for p in bb.parameters())
        assert n == test_the_key_reaches_every_grouped_layer_and_is_absent_by_default.__dict__.setdefault('n', n)


def test_configs_differ_in_the_pooling_only():
    m, s = load(MAX), load(SUM)
    assert s['MODEL']['BACKBONE_3D']['SA_CONFIG'].pop('POOL_METHOD') == 'sum_distinct'
    assert s == m
    for train, ev in EV.items():
        t, e = load(train), load(ev)
        src, tar = t['DATA_CONFIG'], e.pop('DATA_CONFIG_TAR')
        t.pop('DATA_CONFIG_TAR')
        assert e == t                                           # the evaluated block is the only change
        assert tar['RING_PATTERN'].pop('APPLY_AT_EVAL') is True
        for k, v in src['RING_PATTERN'].items():
            assert (tar['RING_PATTERN'][k] == v) == (k not in ('RING_CACHE', 'SHA256')), k
        assert [x['NUM_POINTS'] for x in tar['DATA_PROCESSOR'] if x['NAME'] == 'sample_points'] \
            == [x['NUM_POINTS'] for x in src['DATA_PROCESSOR'] if x['NAME'] == 'sample_points']
        assert (tar['SHIFT_COOR'], tar['LIDAR_CONFIG']) == (src['SHIFT_COOR'], src['LIDAR_CONFIG'])


def brute_down(c, zpad):
    occ, out = {tuple(v) for v in c}, set()
    hi = c.max(0) // 2 + 2
    for z in range(hi[0]):
        for y in range(hi[1]):
            for x in range(hi[2]):
                cz = 2 * z + (0 if zpad else 1)
                if any((cz + i, 2 * y + j, 2 * x + k) in occ for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)):
                    out.add((z, y, x))
    return out


def test_stage_cells_and_window_counts_against_brute_force():
    c = np.unique(np.random.RandomState(0).randint(0, 9, (60, 3)), axis=0)
    for zpad in (True, False):
        assert {tuple(v) for v in down(c, zpad)} == brute_down(c, zpad)
    occ = {tuple(v) for v in c}
    want = [sum((v[0] + i, v[1] + j, v[2] + k) in occ for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)) for v in c]
    assert window_counts(c).tolist() == want


def test_random_centres_are_distinct_uniform_over_points_and_seeded():
    base = torch.rand(40, 3, generator=torch.Generator().manual_seed(1))
    x = torch.cat([base, base[:5].repeat(20, 1)])               # five points copied 20 times by the budget
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(2))]
    xyz = torch.stack([x, x])
    i = random_centres(xyz, 10, [3, 4])
    assert i.dtype == torch.int32 and i.shape == (2, 10)
    assert torch.equal(i, random_centres(xyz, 10, [3, 4])) and not torch.equal(i[0], i[1])
    copied = {tuple(p) for p in base[:5].tolist()}
    hits = 0
    for s in range(400):
        c = x[random_centres(x[None], 10, [s])[0].long()]
        assert len(torch.unique(c, dim=0)) == 10
        hits += sum(tuple(p) in copied for p in c.tolist())
    assert abs(hits / 4000 - 5 / 40) < 0.02                     # drawn as often as the points without copies
    full = x[random_centres(x[None], 60, [0])[0].long()]        # fewer distinct points than centres: all of them, then repeats
    assert len(torch.unique(full, dim=0)) == 40
