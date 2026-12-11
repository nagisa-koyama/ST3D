"""The two-task backward (pcseg/multitask/grads.py): PCGrad on the shared trunk only, equal to torchjd's, and equal on
one and two ranks."""
import multiprocessing as mp
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pcseg.multitask.grads import pcgrad_two, two_task_backward  # noqa: E402


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.trunk = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh())
        self.a, self.b = nn.Linear(8, 3), nn.Linear(8, 2)

    def forward(self, x, ya, yb):
        f = self.trunk(x)
        return ((self.a(f) - ya) ** 2).mean(), ((self.b(f) - yb) ** 2).mean(), f


def _model():
    return _Toy().double()


def _data(conflict, n=8):
    """Targets a multiple of the shared output, of equal or opposite sign: agreeing or conflicting trunk gradients."""
    g = torch.Generator().manual_seed(3)
    x = torch.randn(n, 6, generator=g, dtype=torch.float64)
    m = _model()
    with torch.no_grad():
        m.b.weight.copy_(m.a.weight[:2])
        m.b.bias.copy_(m.a.bias[:2])
        out = m.a(m.trunk(x))
    ya = out + 1.0
    return m, x, ya, out[:, :2] + (-1.0 if conflict else 1.0)


def _split(m):
    return list(m.trunk.parameters()), list(m.a.parameters()), list(m.b.parameters())


def _grads(m):
    return {n: p.grad.clone() for n, p in m.named_parameters()}


@pytest.mark.parametrize('sign', [1, -1])
def test_closed_form_equals_torchjd(sign):
    agg = pytest.importorskip('torchjd.aggregation')
    torch.manual_seed(1)
    for _ in range(20):
        a = torch.randn(40, dtype=torch.float64)
        b = sign * a * 0.8 + 0.3 * torch.randn(40, dtype=torch.float64)
        assert torch.allclose(pcgrad_two(a, b), agg.PCGrad()(torch.stack([a, b])), atol=1e-12)


def test_projection_removes_the_conflict():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    g = pcgrad_two(a, b)
    assert torch.dot(g, a) >= 0 and torch.dot(g, b) >= 0
    assert torch.allclose(g, torch.tensor([0.5, 1.5]))
    z = torch.zeros(2)
    assert torch.equal(pcgrad_two(a, z), a)                # a batch without point labels: the segmentation half is 0


@pytest.mark.parametrize('conflict', [False, True])
def test_equals_mtl_backward(conflict):
    torchjd = pytest.importorskip('torchjd')
    from torchjd.aggregation import PCGrad
    m, x, ya, yb = _data(conflict)
    la, lb, _ = m(x, ya, yb)
    stats = two_task_backward(la, lb, *_split(m), 'pcgrad', {'first': list(m.trunk[0].parameters()),
                                                             'second': list(m.trunk[2].parameters())})
    ours = _grads(m)
    m.zero_grad()
    la, lb, f = m(x, ya, yb)
    torchjd.mtl_backward([la, lb], f, PCGrad())
    ref = _grads(m)
    for n in ref:
        assert torch.allclose(ours[n], ref[n], atol=1e-10), n
    assert (stats['cos'] < 0) == conflict == bool(stats['conflict'])
    assert {'cos_first', 'cos_second'} <= set(stats)


@pytest.mark.parametrize('conflict', [False, True])
def test_sum_mode_is_the_plain_backward(conflict):
    m, x, ya, yb = _data(conflict)
    la, lb, _ = m(x, ya, yb)
    two_task_backward(la, lb, *_split(m), 'sum')
    ours = _grads(m)
    m.zero_grad()
    la, lb, _ = m(x, ya, yb)
    (la + lb).backward()
    for n, g in _grads(m).items():
        assert torch.allclose(ours[n], g, atol=1e-12), n
    with pytest.raises(ValueError):
        two_task_backward(la, lb, *_split(m), 'pcgrads')


def _worker(rank, init, out):
    dist.init_process_group('gloo', init_method='file://' + init, rank=rank, world_size=2)
    try:
        m, x, ya, yb = _data(True)
        s = slice(rank * 4, rank * 4 + 4)
        ddp = nn.parallel.DistributedDataParallel(m)
        ddp.require_backward_grad_sync = False
        la, lb, _ = ddp(x[s], ya[s], yb[s])
        two_task_backward(la, lb, *_split(m), 'pcgrad')
        torch.save(_grads(m), '%s/%d.pt' % (out, rank))
    finally:
        dist.destroy_process_group()


def test_two_ranks_equal_one(tmp_path):
    """The projection acts on the rank-averaged gradients, so two ranks of 4 give the one-process result on 8."""
    m, x, ya, yb = _data(True)
    la, lb, _ = m(x, ya, yb)
    two_task_backward(la, lb, *_split(m), 'pcgrad')
    ref = _grads(m)
    ctx = mp.get_context('spawn')
    ps = [ctx.Process(target=_worker, args=(r, str(tmp_path / 'init'), str(tmp_path))) for r in range(2)]
    [p.start() for p in ps]
    [p.join(120) for p in ps]
    assert [p.exitcode for p in ps] == [0, 0]
    for r in range(2):
        got = torch.load(os.path.join(tmp_path, '%d.pt' % r))
        for n in ref:
            assert torch.allclose(got[n], ref[n], atol=1e-12), (r, n)
