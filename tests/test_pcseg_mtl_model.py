"""MultiTaskCenterPoint and the multi-task configs. Building the detector needs a GPU (CenterHead calls .cuda()),
so those checks skip on CPU; every smoke job runs them first."""
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
import train_mtl  # noqa: E402
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='spconv and CenterHead need a GPU')
NAMES = ('det-xyz', 'det-map', 'joint-xyz', 'joint-map', 'joint-map-pcgrad')


def _cfg(name):
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return train_mtl.load_cfg('cfgs/pcseg/mtl/p64-gt-%s.yaml' % name)
    finally:
        os.chdir(cwd)


def _stub(cfg):
    from pcseg.class_map import build_class_map
    r = np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE, dtype=np.float32)
    vs = next(p.VOXEL_SIZE for p in cfg.DATA_CONFIG.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels')
    n = len(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)
    return SimpleNamespace(
        class_names=list(cfg.CLASS_NAMES), point_cloud_range=r, voxel_size=vs,
        grid_size=np.round((r[3:] - r[:3]) / np.array(vs)).astype(np.int64),
        point_feature_encoder=SimpleNamespace(num_point_features=n),
        class_map=None if cfg.DATA_CONFIG.get('SEG', None) is None else build_class_map(cfg.DATA_CONFIG.SEG.CLASS_MAP))


def _build(name, seed=666):
    cfg = _cfg(name)
    torch.manual_seed(seed)
    return cfg, train_mtl.build_model(cfg, _stub(cfg))


def test_config_family_differs_only_where_it_says():
    c = {n: _cfg(n) for n in NAMES}
    ref = _cfg('det-xyz')
    for n, x in c.items():
        assert x.OPTIMIZATION == ref.OPTIMIZATION and x.CLASS_NAMES == ref.CLASS_NAMES
        for k in ('DATA_AUGMENTOR', 'DATA_PROCESSOR', 'SHIFT_COOR', 'POINT_CLOUD_RANGE', 'INFO_PATH', 'LIDAR_DEVICE'):
            assert x.DATA_CONFIG[k] == ref.DATA_CONFIG[k] and x.DATA_CONFIG_TAR[k] == ref.DATA_CONFIG_TAR[k], (n, k)
        assert (x.DATA_CONFIG.LIDAR_DEVICE, x.DATA_CONFIG_TAR.LIDAR_DEVICE) == (0, 1)
        assert x.DATA_CONFIG_TAR.EVAL_FOV_FILTER is True
        assert ('FACTOR_SWAP' in x.DATA_CONFIG) == ('map' in n) and 'FACTOR_SWAP' not in x.DATA_CONFIG_TAR
        assert ('SEG_HEAD' in x.MODEL) == ('joint' in n)
        assert x.MTL.GRADIENT == ('pcgrad' if 'pcgrad' in n else 'sum')
        m = dict(x.MODEL)
        m.pop('SEG_HEAD', None)
        assert m == dict(ref.MODEL)
    a4 = (ROOT / 'tools/cfgs/pcseg/spunet-p1-a4-intensity.yaml').read_text()
    assert c['joint-map'].DATA_CONFIG.FACTOR_SWAP.INTENSITY.TABLE in a4


def test_detector_config_is_the_detection_row():
    """Everything the detector reads equals da-ieee-access/centerpoint-pandaset-spin2flash.yaml (row 26389)."""
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        ref = cfg_from_yaml_file('cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml', EasyDict())
    finally:
        os.chdir(cwd)
    ours = _cfg('det-xyz')
    assert ours.MODEL == ref.MODEL and ours.OPTIMIZATION == ref.OPTIMIZATION
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        want = {a: v for a, v in ref[k].items() if a != '_BASE_CONFIG_'}
        assert dict(ours[k], DATASET=ref[k].DATASET) == want


@pytest.mark.parametrize('edit, msg', [
    (lambda c: c.DATA_CONFIG.pop('SEG'), 'go together'),
    (lambda c: c.DATA_CONFIG_TAR.update(FACTOR_SWAP={'INTENSITY': {}}), 'belongs to the source'),
    (lambda c: c.DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.update(used_feature_list=['x', 'y', 'z']), 'target'),
    (lambda c: c.MTL.update(GRADIENT='PCGrad'), 'GRADIENT'),
    (lambda c: c.update(SELF_TRAIN={'SRC': {}}), 'source-only')])
def test_check_cfg_refuses(edit, msg):
    c = copy.deepcopy(_cfg('joint-map'))
    edit(c)
    with pytest.raises(ValueError, match=msg):
        train_mtl.check_cfg(c, 'x')


class _PastTheChecks(Exception):
    pass


@pytest.mark.parametrize('world,flags,refused', [
    (2, [], True), (2, ['--sync_bn'], False), (1, [], False), (2, ['--eval_only', '--ckpt', 'x.pth'], False)])
def test_two_rank_training_without_sync_bn_is_refused(monkeypatch, world, flags, refused):
    """BatchNorm statistics of 3 frames per GPU instead of the global 6 (the detection rows before 2026-11-28; user
    2026-12-30). main() must stop before the W&B run is created; the other layouts reach wandb.init."""
    import wandb
    from pcdet.utils import common_utils

    def init(*a, **k):
        raise _PastTheChecks
    monkeypatch.setattr(wandb, 'init', init)
    monkeypatch.setattr(common_utils, 'init_dist_pytorch', lambda *a, **k: (world, 0))
    monkeypatch.chdir(ROOT / 'tools')
    argv = ['--cfg_file', 'cfgs/pcseg/mtl/p64-gt-joint-xyz.yaml', '--batch_size', '6'] + flags
    argv += ['--launcher', 'pytorch'] if world > 1 else []
    with pytest.raises(ValueError if refused else _PastTheChecks, match='sync_bn' if refused else None):
        train_mtl.main(argv)


@gpu
def test_gpu_same_seed_same_detector_and_same_random_state():
    """The joint row starts from the detection-only row's weights, which are ST3D's CenterPoint's, and leaves the
    global RNG where that row leaves it, so the two see the same frames in the same order."""
    from pcdet.models import build_network
    cfg, det = _build('det-xyz')
    state = torch.get_rng_state()
    torch.manual_seed(666)
    ref = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), _stub(cfg))
    assert torch.equal(torch.get_rng_state(), state)
    _, joint = _build('joint-xyz')
    assert torch.equal(torch.get_rng_state(), state)
    r, d, j = ref.state_dict(), det.state_dict(), joint.state_dict()
    assert list(r) == list(d) and all(torch.equal(r[k], d[k]) and torch.equal(r[k], j[k]) for k in r)
    assert all(k.startswith('seg_head.') for k in set(j) - set(r))
    _, other = _build('joint-xyz', seed=667)
    assert not torch.equal(other.seg_head.classifier.weight, joint.seg_head.classifier.weight)


@gpu
def test_gpu_parameter_split_is_a_partition():
    _, m = _build('joint-map')
    shared, det, seg = m.parameter_split()
    ids = [id(p) for p in shared + det + seg]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    names = {id(p): n for n, p in m.named_parameters()}
    assert all(names[id(p)].startswith('backbone_3d.conv') and 'conv_out' not in names[id(p)] for p in shared)
    assert any('backbone_3d.conv_out' in names[id(p)] for p in det)
    assert [id(p) for g in m.trunk_groups().values() for p in g] == [id(p) for p in shared]
    assert _build('det-map')[1].parameter_split()[2] == []


def _batch(m, cfg, labelled=True, n_frames=2):
    rng = np.random.default_rng(0)
    ds = _stub(cfg)
    c = []
    for b in range(n_frames):
        xy = rng.integers(500, 1000, size=(6000, 2))
        z = rng.integers(8, 24, size=(6000, 1))
        u = np.unique(np.concatenate([z, xy], 1), axis=0)
        c.append(np.concatenate([np.full((len(u), 1), b), u], 1))
    c = np.concatenate(c)
    f = ds.point_feature_encoder.num_point_features
    vox = np.zeros((len(c), 10, f), dtype=np.float32)
    vox[:, 0, :3] = ds.point_cloud_range[:3] + (c[:, :0:-1] + 0.5) * np.array(ds.voxel_size)
    if f > 3:
        vox[:, 0, 3] = rng.random(len(c))
    gt = np.zeros((n_frames, 2, 8), dtype=np.float32)
    gt[:, 0] = [5, 3, 0, 4, 2, 1.5, 0.3, 1]
    gt[:, 1] = [-8, 6, 0, 0.8, 0.8, 1.7, 0, 2]
    lab = torch.from_numpy(rng.integers(-1, 17, size=len(c))) if labelled else torch.full((len(c),), -1)
    return {'batch_size': n_frames, 'voxels': torch.from_numpy(vox).cuda(),
            'voxel_coords': torch.from_numpy(c).float().cuda(), 'voxel_num_points': torch.ones(len(c)).cuda(),
            'gt_boxes': torch.from_numpy(gt).cuda(), 'seg_voxel_label': lab.long()}



@gpu
def test_gpu_each_loss_reaches_the_parameters_the_split_says():
    cfg, m = _build('joint-map')
    m.cuda().train()
    shared, det, seg = m.parameter_split()
    for task, own, other in (('det', det, seg), ('seg', seg, det)):
        losses, _, _ = m(_batch(m, cfg))
        g = torch.autograd.grad(losses[task], shared + own, allow_unused=True)
        assert all(x is not None for x in g), task
        losses, _, _ = m(_batch(m, cfg))
        assert all(x is None for x in torch.autograd.grad(losses[task], other, allow_unused=True)), task


@gpu
def test_gpu_decoder_rows_are_the_input_voxels():
    """Logit i belongs to voxel i: permuting the input voxels permutes the logits."""
    cfg, m = _build('joint-map')
    m.cuda().eval()
    b = _batch(m, cfg)
    perm = torch.randperm(len(b['voxels']))
    keys = ('voxels', 'voxel_coords', 'voxel_num_points')
    with torch.no_grad():
        run = lambda x: m.seg_head(m.backbone_3d(m.vfe(x)))  # noqa: E731
        a = run({k: v for k, v in b.items()})
        c = run({k: (v[perm.cuda()] if k in keys else v) for k, v in b.items()})
    assert a.shape == (len(b['voxels']), 17)
    assert torch.allclose(a[perm.cuda()], c, atol=1e-3)


@gpu
def test_gpu_unlabelled_batch_trains_detection_only():
    from pcseg.multitask.grads import two_task_backward
    cfg, m = _build('joint-map-pcgrad')
    m.cuda().train()
    split = m.parameter_split()
    losses, _, _ = m(_batch(m, cfg, labelled=False))
    assert float(losses['seg']) == 0.0
    s = two_task_backward(losses['det'], losses['seg'], *split, 'pcgrad', m.trunk_groups())
    assert s['norm_seg'] == 0 and s['conflict'] == 0 and s['norm_det'] > 0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


@gpu
def test_gpu_detection_loss_is_unchanged_by_the_decoder():
    cfg, d = _build('det-map')
    _, j = _build('joint-map')
    la = d.cuda().train()(_batch(d, cfg))[0]['det']
    lb = j.cuda().train()(_batch(j, cfg))[0]['det']
    assert torch.allclose(la, lb, rtol=5e-4)              # two identical runs differ by 1e-4 (job 39443)


def _step(m, batch, ddp=None):
    """Losses, each task's rank-averaged gradients (trunk, own head), and what two_task_backward leaves in .grad."""
    from pcseg.multitask.grads import _average, _flat, two_task_backward
    shared, det, seg = m.parameter_split()
    if ddp is not None:
        ddp.require_backward_grad_sync = False
    losses, _, _ = (ddp or m)(dict(batch))                   # a forward writes into its batch
    out, n = {'loss_' + k: float(v) for k, v in losses.items()}, len(shared)
    for k, own in (('det', det), ('seg', seg)):
        g = torch.autograd.grad(losses[k], shared + own, retain_graph=True, allow_unused=True)
        out[k + '_trunk'] = _average(_flat(g[:n], shared)).cpu()
        out[k + '_own'] = _average(_flat(g[n:], own)).cpu()
    for mode in ('sum', 'pcgrad'):
        losses, _, _ = (ddp or m)(dict(batch))
        two_task_backward(losses['det'], losses['seg'], shared, det, seg, mode, m.trunk_groups())
        out[mode] = torch.cat([p.grad.reshape(-1) for p in m.parameters()]).cpu()
    return out


def _frame(batch, b):
    keep = batch['voxel_coords'][:, 0] == b
    out = {k: batch[k][keep].clone() for k in ('voxels', 'voxel_coords', 'voxel_num_points')}
    out['voxel_coords'][:, 0] = 0
    return dict(out, batch_size=1, gt_boxes=batch['gt_boxes'][b:b + 1],
                seg_voxel_label=batch['seg_voxel_label'][keep.cpu()])


def _unlabel_second(batch):
    batch['seg_voxel_label'][batch['voxel_coords'][:, 0].cpu() == 1] = -1
    return batch


def _ddp_worker(rank, init, out):
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method='file://' + init, rank=rank, world_size=2)
    try:
        cfg, m = _build('joint-map')
        m = torch.nn.SyncBatchNorm.convert_sync_batchnorm(m).cuda().train()
        ddp = torch.nn.parallel.DistributedDataParallel(m, device_ids=[0])
        torch.save(_step(m, _frame(_unlabel_second(_batch(m, cfg)), rank), ddp), '%s/%d.pt' % (out, rank))
    finally:
        dist.destroy_process_group()


@gpu
def test_gpu_two_ranks_equal_one(tmp_path):
    """Two ranks (gloo, sharing one GPU) with SyncBatchNorm, one frame each, the second without point labels, against
    one process on both frames. The GPU kernels are not deterministic (two identical runs differ by 6-8 % in the
    detection trunk gradient of this synthetic batch, 0.1 % in the segmentation's; job 39443), so the bar is the
    run-to-run difference measured here, not a constant."""
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    ps = [ctx.Process(target=_ddp_worker, args=(r, str(tmp_path / 'init'), str(tmp_path))) for r in range(2)]
    [p.start() for p in ps]
    [p.join(300) for p in ps]
    assert [p.exitcode for p in ps] == [0, 0]
    got = [torch.load(str(tmp_path / ('%d.pt' % r)), weights_only=False) for r in range(2)]

    def one():
        cfg, m = _build('joint-map')
        return _step(m.cuda().train(), _unlabel_second(_batch(m, cfg)))
    runs = [one() for _ in range(3)]
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    for k in ('det_trunk', 'det_own', 'seg_trunk', 'seg_own'):
        noise = max(rel(runs[1][k], runs[0][k]), rel(runs[2][k], runs[0][k]), rel(runs[2][k], runs[1][k]))
        d = rel(got[0][k], runs[0][k])
        print('%s: two ranks %.1e, run to run %.1e' % (k, d, noise))
        assert d < 3 * noise, k
        assert noise < (0.2 if 'det' in k else 1e-2), k
    for k in ('sum', 'pcgrad', 'det_trunk', 'seg_trunk'):
        assert torch.equal(got[0][k], got[1][k]), k                       # the ranks step identically
    # Every labelled voxel sits on rank 0, so its loss is W times the global mean and rank 1's is 0.
    assert got[1]['loss_seg'] == 0 and abs(got[0]['loss_seg'] / 2 - runs[0]['loss_seg']) < 1e-3
