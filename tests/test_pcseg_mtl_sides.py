"""Scoring the multi-task rows on both sensors and under AdaBN (experiments_md 20261211_01 §7)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = str(ROOT / 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import _init_path  # noqa: F401,E402
import pcseg_mtl_eval as E  # noqa: E402
import pcseg_mtl_sides as S  # noqa: E402
from test_pcseg_mtl_data import DATA, _cfg, _dataset, _Log  # noqa: E402

needs_data = pytest.mark.skipif(not os.path.isdir(DATA), reason='PandaSet absent')


def _local(ds):
    for i in ds.pandaset_infos:                    # the infos bake the container path /root/ST3D/data
        for k in ('lidar_path', 'cuboids_path'):
            i[k] = i[k].replace('/root/ST3D/data/pandaset', DATA)
    return ds


@pytest.mark.parametrize('target,source,word', [
    (5, 1, 'larger'), (2, 0, 'larger'), (5, 4, 'same'), (2, 3.9, 'same'), (2, 4, 'smaller'), (1, 4, 'source only'),
    (1.9, 2.1, 'unclear'), (1.9, 1.9, 'no gain'), (0, -5, 'no gain'), (-2, 5, 'costs'), (-3, -9, 'costs')])
def test_side_word(target, source, word):
    assert word in S.side_word(target, source)


@pytest.mark.parametrize('plain,adapted,word', [
    (4, 4, 'stays'), (2, 9, 'stays'), (4, 1, 'gone'), (2.5, 1.5, 'unclear'), (0, 3, 'only after'), (1.5, 2.5, 'unclear'),
    (1, 1, 'no gain'), (-4, 1, 'no gain'), (3, -3, 'gone')])
def test_adabn_word(plain, adapted, word):
    assert word in S.adabn_word(plain, adapted)


def test_readings_take_the_gain_within_one_input():
    base = {'target': 30., 'source': 50., 'target_adabn': 25., 'target_adabn_cone': 33.}
    plus = {'det_xyz': 0., 'joint_xyz': 1., 'det_map': 10., 'joint_map': 15.}
    bev = {r: {a: {c: v + p for c in S.CLASSES} for a, v in base.items()} for r, p in plus.items()}
    bev['joint_map']['target']['Pedestrian'] += 4
    r = S.readings(bev)
    assert r['xyz Car']['gain']['target'] == 1 and r['map Car']['gain']['source'] == 5
    assert 'same' in r['map Car']['sides'] and 'larger' in r['map Pedestrian']['sides']
    assert r['map Pedestrian']['sensor_gap'] == {'det': 20., 'joint': 16.}
    assert r['adabn_effect']['det_xyz']['Car']['target_adabn']['word'] == 'costs'
    assert r['adabn_effect']['det_xyz']['Car']['target_adabn_cone']['word'] == 'helps'


def test_check_arm_refuses_the_wrong_folder(tmp_path):
    def put(arm, **kw):
        info = dict({'arm': arm, 'cfg': 'p64-gt-det-xyz', 'ckpt': '/storage/wandb/x/files/ckpt/checkpoint_epoch_115.pth',
                     'epoch': 115, 'subset': False, 'device': 1, 'adabn': None}, **kw)
        (tmp_path / arm).mkdir(exist_ok=True)
        (tmp_path / arm / 'arm.json').write_text(json.dumps(info))
    put('target')
    S.check_arm(str(tmp_path), 'target')
    for arm, kw in (('target', {'subset': True}), ('target', {'device': 0}), ('source', {}),     # source on PandarGT
                    ('target_adabn', {}), ('target_adabn_cone', {'adabn': {'cone': False}})):
        put(arm, **kw)
        with pytest.raises(RuntimeError):
            S.check_arm(str(tmp_path), arm)
    put('target', epoch=110)
    with pytest.raises(RuntimeError):
        S.check_arm(str(tmp_path), 'target', 'det_xyz')


@needs_data
def test_source_block_reads_the_training_input_and_changes_nothing_else():
    cfg = _cfg('joint-map')
    plain = _dataset(cfg, 'DATA_CONFIG', training=False)                       # the map is off in eval mode by default
    assert plain.factor_ops is None
    cfg.EVAL_SOURCE = E.source_block(cfg)
    assert 'FACTOR_SWAP_EVAL' not in cfg.DATA_CONFIG
    mapped = _dataset(cfg, 'EVAL_SOURCE', training=False)
    train = _dataset(cfg, 'DATA_CONFIG', training=True)
    assert mapped.device == 0 and len(mapped) == len(plain) == 1600
    i = next(k for k, x in enumerate(plain.pandaset_infos) if x['sequence'] in plain.labelled)
    a, b = plain[i], mapped[i]
    for k in a:
        if k in ('points', 'voxels'):
            assert np.array_equal(a[k][..., :3], b[k][..., :3]) and not np.array_equal(a[k][..., 3], b[k][..., 3])
        elif isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
    info = mapped.pandaset_infos[i]                                           # the operator is the training one
    pose = mapped._get_pose(info)
    x, y = mapped._get_lidar_points(info, pose), train._get_lidar_points(info, pose)
    assert np.array_equal(x[:, :4], y[:, :4])        # the training set holds no labels of a val sequence
    cfg = _cfg('joint-xyz')
    assert 'FACTOR_SWAP_EVAL' not in E.source_block(cfg)


@needs_data
@pytest.mark.parametrize('name', ['det-xyz', 'joint-map'])
def test_statistics_batches_hold_target_train_clouds_and_no_label(name, monkeypatch):
    from pcdet.utils import adabn_utils
    from pcseg.multitask.dataset import register
    monkeypatch.chdir(ROOT / 'tools')
    register()
    cfg = _cfg(name)
    block = E.stats_block(cfg)
    assert 'SEG' not in block and (name == 'det-xyz') == ('SEG' not in cfg.DATA_CONFIG_TAR)
    raw = adabn_utils.train_split_stats_loader(block, cfg.CLASS_NAMES, cfg.ONTOLOGY, 1000, 4, 0, _Log())
    ds = _local(raw.dataset.dataset)
    assert ds.device == 1 and len(ds) == 4880 and len(raw.dataset) == 1000 and ds.factor_ops is None
    loader = E.WithoutLabels(raw)
    assert len(loader) == 250
    batch = next(iter(loader))
    assert 'gt_boxes' not in batch and not any('label' in k for k in batch)
    assert batch['voxels'].shape[-1] == (3 if name == 'det-xyz' else 4)
    # The network reads the same voxels as in the evaluation of a block WITH labels.
    cfg2 = _cfg(name)
    full = adabn_utils.train_split_stats_loader(cfg2.DATA_CONFIG_TAR, cfg.CLASS_NAMES, cfg.ONTOLOGY, 1000, 4, 0, _Log())
    _local(full.dataset.dataset)
    other = next(iter(full))
    for k in ('voxels', 'voxel_coords', 'voxel_num_points'):
        assert np.array_equal(batch[k], other[k]), k


def test_with_a_label_the_statistics_stop():
    with pytest.raises(RuntimeError, match='label'):
        next(iter(E.WithoutLabels([{'voxels': 0, 'gt_boxes': 1, 'seg_voxel_label': 2}])))


def test_load_exactly_refuses_another_config(tmp_path):
    net = torch.nn.Linear(2, 2)
    f = str(tmp_path / 'c.pth')
    torch.save({'model_state': {'weight': net.weight}, 'epoch': 3}, f)
    with pytest.raises(RuntimeError, match='does not fit'):
        E.load_exactly(net, f, _Log())
    torch.save({'model_state': {'weight': torch.zeros(3, 2), 'bias': net.bias}, 'epoch': 3}, f)
    with pytest.raises(RuntimeError, match='does not fit'):
        E.load_exactly(net, f, _Log())


class _SegOnly(torch.nn.Module):
    """The layout of a segmentation-only row: the detector's layers exist and never run."""
    seg_only = True

    def __init__(self, decoder_runs=True):
        super().__init__()
        self.backbone_3d = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
        self.seg_head = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
        self.dense_head = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
        self.decoder_runs = decoder_runs
        for m in (self.backbone_3d[0], self.seg_head[0], self.dense_head[0]):
            m.running_mean.fill_(3.0)

    def forward(self, batch):
        x = self.backbone_3d(batch['x'])
        return self.seg_head(x + 1) if self.decoder_runs else x


def _adapt(model, monkeypatch, cone=False):
    from types import SimpleNamespace

    from pcdet.utils import adabn_utils
    rng = torch.Generator().manual_seed(0)
    batches = [{'x': 5 + 2 * torch.randn(64, 2, generator=rng), 'gt_boxes': 1} for _ in range(4)]
    real = adabn_utils.reestimate_bn
    monkeypatch.setattr(adabn_utils, 'train_split_stats_loader', lambda *a, **k: batches)
    monkeypatch.setattr(adabn_utils, 'reestimate_bn', lambda m, l, g=None, **k: real(m, l, None, to_gpu=False, **k))
    cfg = SimpleNamespace(CLASS_NAMES=[], get=lambda k, d=None: d)
    monkeypatch.setattr(E, 'stats_block', lambda cfg: None)
    log = SimpleNamespace(info=lambda *a: None)
    return E.adapt(model, cfg, cone, SimpleNamespace(stats_frames=4, stats_batch=1, workers=0), log)


def test_a_segmentation_only_row_adapts_the_layers_it_runs_and_no_other(monkeypatch):
    m = _SegOnly()
    info = _adapt(m, monkeypatch)
    assert set(info['gap']) == {'backbone_3d', 'seg_head'} and info['layers'] == 2
    assert abs(float(m.backbone_3d[0].running_mean.mean()) - 5) < 0.5        # the new clouds'
    assert torch.equal(m.dense_head[0].running_mean, torch.full((2,), 3.0))  # never run: as in the checkpoint
    with pytest.raises(ValueError, match='BEV'):
        _adapt(_SegOnly(), monkeypatch, cone=True)


def test_a_layer_that_no_batch_reached_stops_the_scoring(monkeypatch):
    with pytest.raises(RuntimeError, match='no statistics reached 1 BatchNorm layers'):
        _adapt(_SegOnly(decoder_runs=False), monkeypatch)
