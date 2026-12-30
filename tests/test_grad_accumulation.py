"""OPTIMIZATION.GRAD_ACCUM_STEPS (T05 item 180): N batches averaged into one update equal one N-times larger batch.

The equality is exact only without BatchNorm: with it, each batch keeps its own statistics, which is the point of the key
(8 GPUs x 4 frames without SyncBN, reproduced on 2 GPUs x 4 frames x 4 batches).
"""
import multiprocessing as mp
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
from easydict import EasyDict  # noqa: E402
from train_utils import train_utils  # noqa: E402


class _Bar:
    def set_postfix(self, *a, **k):
        pass

    def refresh(self):
        pass


class _Loader(list):
    dataset = SimpleNamespace(dataset=SimpleNamespace(dataset_ontology='toy'))


class _Scheduler:
    def __init__(self):
        self.seen = []

    def step(self, it):
        self.seen.append(it)


class _CountingAdam(torch.optim.Adam):
    updates = 0

    def step(self, *a, **k):
        self.updates += 1
        return super().step(*a, **k)


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(5, 7), nn.ReLU(), nn.Linear(7, 1)).double()


def _batches(n, size=2):
    g = torch.Generator().manual_seed(3)
    return [(torch.randn(size, 5, generator=g, dtype=torch.float64), 9 * torch.randn(size, 1, generator=g, dtype=torch.float64))
            for _ in range(n)]


def _model_func(model, batch):
    loss = ((model(batch[0]) - batch[1]) ** 2).mean()
    return loss, {}, {}


def _train(model, batches, monkeypatch=None, **optim):
    train_utils.wandb = SimpleNamespace(log=lambda *a, **k: None)
    opt = _CountingAdam(model.parameters(), lr=0.01)
    sched = _Scheduler()
    loader = _Loader(batches)
    it = train_utils.train_one_epoch(
        model, opt, [loader], _model_func, sched, 0, EasyDict(GRAD_NORM_CLIP=1.0, **optim), 0, _Bar(),
        [len(loader)], [iter(loader)])
    return model, opt, sched, it


def _reference(model, batches):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for b in batches:
        opt.zero_grad()
        _model_func(model, b)[0].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def _same(a, b, tol=1e-12):
    return all(torch.allclose(x, y, atol=tol, rtol=0) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def _merge(batches):
    return tuple(torch.cat(x) for x in zip(*batches))


@pytest.fixture(autouse=True)
def _keep_wandb():
    saved = train_utils.wandb
    yield
    train_utils.wandb = saved


@pytest.mark.parametrize('optim', [{}, {'GRAD_ACCUM_STEPS': 1}])
def test_absent_or_one_is_the_old_loop(optim):
    b = _batches(5)
    m, opt, sched, it = _train(_model(), b, **optim)
    assert _same(m, _reference(_model(), b), tol=0)
    assert (opt.updates, it, sched.seen) == (5, 5, [0, 1, 2, 3, 4])


def test_four_batches_of_two_equal_two_updates_of_eight():
    b = _batches(8)
    m, opt, sched, it = _train(_model(), b, GRAD_ACCUM_STEPS=4)
    assert _same(m, _reference(_model(), [_merge(b[:4]), _merge(b[4:])]))
    assert not _same(m, _reference(_model(), b), tol=1e-4)
    assert (opt.updates, it, sched.seen) == (2, 8, list(range(8)))   # the LR schedule still runs per batch


def test_the_smaller_last_group_keeps_its_scale():
    b = _batches(5)
    m, opt, _, _ = _train(_model(), b, GRAD_ACCUM_STEPS=4)
    assert opt.updates == 2
    assert _same(m, _reference(_model(), [_merge(b[:4]), b[4]]))


def test_groups_of_the_nuscenes_oracle_epoch():
    per_rank = -(-(-(-28130 // 2)) // 4)
    last = [i for i in range(per_rank) if train_utils.grad_accumulation_group(i, per_rank, 4)[2]]
    assert per_rank == 3517 and len(last) == -(-(-(-28130 // 8)) // 4) == 880 and last[-1] == per_rank - 1


def test_the_real_optimizer_and_schedule_update_once_per_group():
    """adam_onecycle: weight decay and Adam run once per group, at the rate the schedule has at the group's last batch."""
    from train_utils.optimization import build_optimizer, build_scheduler
    cfg = EasyDict(OPTIMIZER='adam_onecycle', LR=0.003, WEIGHT_DECAY=0.01, MOMENTUM=0.9, MOMS=[0.95, 0.85], PCT_START=0.4,
                   DIV_FACTOR=10, GRAD_NORM_CLIP=1.0, LR_WARMUP=False)
    train_utils.wandb = SimpleNamespace(log=lambda *a, **k: None)
    b = _batches(8)
    a, ref = _model(), _model()
    opt = build_optimizer(a, cfg)
    sched, _ = build_scheduler(opt, total_iters_each_epoch=8, total_epochs=1, last_epoch=-1, optim_cfg=cfg)
    loader = _Loader(b)
    train_utils.train_one_epoch(a, opt, [loader], _model_func, sched, 0, EasyDict(cfg, GRAD_ACCUM_STEPS=4), 0, _Bar(),
                                [8], [iter(loader)])
    ropt = build_optimizer(ref, cfg)
    rsched, _ = build_scheduler(ropt, total_iters_each_epoch=8, total_epochs=1, last_epoch=-1, optim_cfg=cfg)
    for group, last in ((b[:4], 3), (b[4:], 7)):
        rsched.step(last)
        ropt.zero_grad()
        _model_func(ref, _merge(group))[0].backward()
        nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
        ropt.step()
    assert _same(a, ref) and not _same(a, _model(), tol=1e-5)


def test_config_changes_the_batch_alone(monkeypatch):
    import copy
    from pcdet.config import cfg as shared, cfg_from_yaml_file
    monkeypatch.chdir(ROOT / 'tools')
    base, new = (cfg_from_yaml_file(f, EasyDict(ROOT_DIR=shared.ROOT_DIR, LOCAL_RANK=0)) for f in (
        'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes.yaml',
        'cfgs/da-ieee-access-analysis/item180/centerpoint-sourceonly-nuscenes-batch32.yaml'))
    base, new = copy.deepcopy(base), copy.deepcopy(new)
    assert (new.OPTIMIZATION.pop('BATCH_SIZE_PER_GPU'), new.OPTIMIZATION.pop('GRAD_ACCUM_STEPS')) == (4, 4)
    assert base.OPTIMIZATION.pop('BATCH_SIZE_PER_GPU') == 3 and 'GRAD_ACCUM_STEPS' not in base.OPTIMIZATION
    for c in (base, new):
        c.pop('_BASE_CONFIG_', None)
    assert base == new and base.OPTIMIZATION.LR == 0.003 and base.OPTIMIZATION.NUM_EPOCHS == 20


def test_backward_together_is_refused():
    with pytest.raises(AssertionError, match='BACKWARD_TOGETHER'):
        _train(_model(), _batches(2), GRAD_ACCUM_STEPS=2, BACKWARD_TOGETHER=True)


def _worker(rank, port, queue):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=2)
    b = _batches(8)
    m = nn.parallel.DistributedDataParallel(_model())
    _train(m, b[rank::2], GRAD_ACCUM_STEPS=4)
    queue.put((rank, [v.numpy() for v in m.module.state_dict().values()]))
    dist.barrier()
    dist.destroy_process_group()


def test_two_ranks_times_four_batches_equal_one_large_batch():
    import socket
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(r, port, q)) for r in range(2)]
    [p.start() for p in ps]
    got = dict(q.get(timeout=100) for _ in ps)
    [p.join(timeout=30) for p in ps]
    want = list(_reference(_model(), [_merge(_batches(8))]).state_dict().values())
    for r in range(2):
        assert all(torch.allclose(torch.from_numpy(x), y, atol=1e-12, rtol=0) for x, y in zip(got[r], want))
