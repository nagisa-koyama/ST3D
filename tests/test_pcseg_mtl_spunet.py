"""SpUNet with CenterPoint's detection head (experiments_md 20261230_02 §5): the segmentation side is the segmentation
row's sample for sample, the boxes are ST3D's and follow the points, and the BEV map and the boxes share one frame.
spconv runs on a GPU only, so the network's checks skip on CPU; analysis/pcseg_mtl_spunet_smoke.sh runs them."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='spconv needs a GPU')
data = pytest.mark.skipif(not os.path.isdir('/home/koyama/data/pandaset/dataset'), reason='PandaSet absent')
SEG = 'cfgs/pcseg/spunet-pandaset%s.yaml'


class _Log:
    def info(self, *a, **k):
        pass
    warning = info


def _in_tools(f):
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return f()
    finally:
        os.chdir(cwd)


def _entry():
    import train_mtl_spunet
    return train_mtl_spunet


def _cfg(name='64-xyz'):
    import train_seg
    return _in_tools(lambda: train_seg.load_cfg(SEG % name))


def _det():
    d = _in_tools(lambda: _entry().load_detection(_entry().DETECTION))
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        d.ROW[k].DATA_PATH = '/home/koyama/data/pandaset'                # absolute: the tests do not run from tools/
    return d


def _fix_paths(ds):
    for i in ds.boxes.pandaset_infos if hasattr(ds, 'boxes') else ds.pandaset_infos:      # baked container paths
        for k in ('lidar_path', 'cuboids_path'):
            i[k] = i[k].replace('/root/ST3D/data/pandaset', '/home/koyama/data/pandaset')
    return ds


_CACHE = {}


def _train(name='64-xyz'):
    if name not in _CACHE:
        sets = _in_tools(lambda: _entry().build_datasets(_det(), 'joint', _cfg(name)))
        _fix_paths(sets['train'])
        ref = _in_tools(lambda: __import__('train_seg').build_datasets(_cfg(name)))['train']
        _CACHE[name] = sets['train'], ref
    return _CACHE[name]


def _frames(ds, n=42):
    return np.linspace(0, len(ds) - 1, num=n).round().astype(int).tolist()


# --- data -----------------------------------------------------------------------------------------------------------

@data
@pytest.mark.parametrize('name', ['64-xyz', 'gt-xyz'])
def test_segmentation_sample_is_the_segmentation_rows(name):
    """bug_prevention_checklist rule 8, 42 augmented training frames: every key, and the random state afterwards."""
    ours, ref = _train(name)
    assert ours.frames == ref.frames and len(ref) == 3600
    for i in _frames(ref):
        np.random.seed(i)
        a = ours[i]
        after = np.random.get_state()[1].copy(), np.random.get_state()[2]
        np.random.seed(i)
        b = ref[i]
        assert np.array_equal(after[0], np.random.get_state()[1]) and after[1] == np.random.get_state()[2]
        assert set(a) - set(b) == {'bev_cell0', 'bev_shift', 'gt_boxes'}
        for k in b:
            assert np.array_equal(a[k], b[k]), (i, k)


@data
@pytest.mark.parametrize('name, block', [('64-xyz', 'DATA_CONFIG'), ('gt-xyz', 'DATA_CONFIG_TAR')])
def test_boxes_are_st3ds(name, block):
    """42 frames without augmentation: classes, boxes, order, zero-point filter and range filter of prepare_data."""
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    ours, _ = _train(name)
    row = _det().ROW
    d = row[block]
    d.DATA_AUGMENTOR.DISABLE_AUG_LIST = [a.NAME for a in d.DATA_AUGMENTOR.AUG_CONFIG_LIST]
    ref = _fix_paths(_in_tools(lambda: PandasetDataset(dataset_cfg=d, class_names=list(row.CLASS_NAMES), training=True,
                                                       logger=_Log(), model_ontology=row.ONTOLOGY)))
    index = {(i['sequence'], int(i['frame_idx'])): k for k, i in enumerate(ref.pandaset_infos)}
    aug, ours.aug = ours.aug, None
    total = 0
    try:
        for i in _frames(ours):
            s = ours[i]
            got = s['gt_boxes'].copy()
            got[:, :3] += s['bev_shift']
            want = ref[index[ours.frames[i]]]['gt_boxes']
            assert got.shape == want.shape, (i, got.shape, want.shape)
            d = got - want
            d[:, 6] -= 2 * np.pi * np.round(d[:, 6] / (2 * np.pi))       # the head reads the heading's sine and cosine
            assert np.abs(d).max(initial=0) < 1e-5, i
            total += len(want)
    finally:
        ours.aug = aug
    assert total > 100


def test_boxes_follow_the_points_through_the_augmentation():
    """The corners of the augmented boxes are the corners sent through the points' augmentation, for 60 seeds: with and
    without the rotation and each flip."""
    from pcdet.utils.box_utils import boxes_to_corners_3d
    from pcseg.multitask.seg_boxes import augment_boxes
    from pcseg.pandaset_seg import augment
    cfg = {'ROTATE_Z_PROB': 0.5, 'SCALE': [0.9, 1.1], 'FLIP_PROB': 0.5, 'JITTER': [0.005, 0.02]}
    rng = np.random.default_rng(0)
    b = np.concatenate([rng.uniform(-50, 50, (30, 2)), rng.uniform(-1, 2, (30, 1)), rng.uniform(0.5, 5, (30, 3)),
                        rng.uniform(-3, 3, (30, 1))], 1).astype(np.float32)
    c = boxes_to_corners_3d(b).reshape(-1, 3)
    c = (c.numpy() if torch.is_tensor(c) else c).astype(np.float32)
    seen = set()
    for seed in range(60):
        out = augment_boxes(b, np.random.default_rng(seed), cfg)
        pts = augment(c, np.random.default_rng(seed), dict(cfg, JITTER=None)).reshape(30, 8, 3)
        got = np.asarray(boxes_to_corners_3d(out)).reshape(30, 8, 3)
        d = np.linalg.norm(pts[:, :, None] - got[:, None], axis=-1)
        assert d.min(2).max() < 1e-3 and d.min(1).max() < 1e-3, seed
        # the front face stays the front face: a heading off by pi would pass the corner test
        front = pts[:, [0, 1, 4, 5]].mean(1) - pts.mean(1)
        h = np.stack([np.cos(out[:, 6]), np.sin(out[:, 6])], 1)
        assert ((front[:, :2] * h).sum(1) > 0).all(), seed
        r = np.random.default_rng(seed)
        turn = r.random() < 0.5
        r.uniform() if turn else None
        r.uniform()
        seen.add((turn, r.random() < 0.5, r.random() < 0.5))
        assert (np.abs(out[:, 6]) <= np.pi + 1e-6).all()
    assert len(seen) == 8


@data
@pytest.mark.parametrize('name', ['64-xyz', 'gt-xyz'])
def test_bev_cells_and_boxes_share_one_frame(name):
    """Every voxel, moved by the sample's BEV shift, lies in the detector's cell its bottleneck index names; the shift is at
    most half a cell; and the boxes hold their own class's points once the shift is taken off."""
    from pcseg.multitask.spunet_det import boxes_dump
    ours, _ = _train(name)
    lo = ours.range[:3]
    assert lo.tolist() == [-75.2, -75.2, -2.0] or np.allclose(lo, [-75.2, -75.2, -2.0])
    shifts = []
    for i in _frames(ours, 12):
        np.random.seed(i)
        s = ours[i]
        cell = s['grid_coord'] // 16 - s['bev_cell0']
        rel = s['feat'][:, :3] - s['bev_shift'] - (lo + 0.8 * cell)
        assert rel.min() > -1e-3 and rel.max() < 0.8 + 1e-3, i
        assert np.abs(s['bev_shift']).max() <= 0.4 + 1e-5
        shifts.append(s['bev_shift'])
    assert np.std(shifts, axis=0).min() > 0.05                          # the origin does differ between samples
    rows = boxes_dump(ours, n_frames=12)
    car = [sum(r['Car'].get(k, 0) for r in rows) for k in ('matching', 'labelled_voxels')]
    assert car[1] > 1000 and car[0] / car[1] > 0.9, car


@data
def test_scoring_set_reads_every_val_frame_in_the_metrics_order():
    ds = _fix_paths(_in_tools(lambda: _entry().scoring_set(_det(), _cfg())))
    assert len(ds) == len(ds.boxes.pandaset_infos) == 1600 and len(ds.labelled) == 15
    for i in (0, 799, 1599):
        assert ds.frames[i] == (ds.boxes.pandaset_infos[i]['sequence'], int(ds.boxes.pandaset_infos[i]['frame_idx']))
    from pcseg import IGNORE
    un = next(i for i, f in enumerate(ds.frames) if f[0] not in ds.labelled)
    la = next(i for i, f in enumerate(ds.frames) if f[0] in ds.labelled)
    a, b = ds[un], ds[la]
    assert (a['origin_segment'] == IGNORE).all() and (b['origin_segment'] != IGNORE).any()
    assert 'gt_boxes' not in a and len(a['origin_coord']) > 50000
    import train_seg
    ref = _in_tools(lambda: train_seg.build_datasets(_cfg()))['val']
    r = ref[ref.frames.index(ds.frames[la])]
    for k in r:
        assert np.array_equal(r[k], b[k]), k


def test_collate_pads_with_background():
    from pcseg.multitask.seg_boxes import collate_boxes
    def s(n):  # noqa: E306
        return {'grid_coord': np.zeros((3, 3), int), 'feat': np.zeros((3, 4), np.float32), 'segment': np.zeros(3, int),
                'frame_key': 'x', 'bev_cell0': np.zeros(3, int), 'bev_shift': np.zeros(3, np.float32),
                'gt_boxes': np.ones((n, 8), np.float32)}
    out = collate_boxes([s(0), s(2)])
    assert out['gt_boxes'].shape == (2, 2, 8) and out['gt_boxes'][0].abs().sum() == 0 and out['gt_boxes'][1].sum() == 16
    assert collate_boxes([s(0)])['gt_boxes'].shape == (1, 1, 8)


def test_config_refuses_what_it_cannot_box():
    m, c = _entry(), _cfg()
    c.DATA.EVAL_PERTURB = {'CONE': {}}
    with pytest.raises(ValueError, match='EVAL_PERTURB'):
        m.check_data(c)
    c.DATA.NAME = 'SemanticKittiSeg'
    with pytest.raises(ValueError, match='PandaSet, nuScenes and Waymo only'):
        m.check_data(c)
    own, rest = m.parse_args(['--cfg_file', 'a', '--task', 'joint', '--batch_size', '12', '--score', 'b', '--set', 'X.Y', '1'])
    assert own.score == ['b'] and rest == ['--cfg_file', 'a', '--batch_size', '12', '--set', 'X.Y', '1']


# --- network --------------------------------------------------------------------------------------------------------

@pytest.fixture
def cpu_cuda(monkeypatch):
    """CenterHead calls .cuda() while it is built; on CPU let it be a no-op."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)


def _model(task='joint', seed=666, name='64-xyz'):
    torch.manual_seed(seed)
    return _entry().build_model(_det(), task, _cfg(name), 17)


def test_same_seed_same_spunet_and_same_random_state(cpu_cuda):
    import train_seg
    torch.manual_seed(666)
    ref = train_seg.build_model(_cfg(), 17)
    state = torch.get_rng_state()
    for task in ('joint', 'det'):
        m = _model(task)
        assert torch.equal(torch.get_rng_state(), state)
        a, b = ref.state_dict(), m.state_dict()
        assert list(a) == [k for k in b if not k.startswith('det.')] and all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(_model(seed=667).det.compress[0].weight, m.det.compress[0].weight)


def test_parameter_split_is_a_partition(cpu_cuda):
    m = _model()
    shared, det, seg = m.parameter_split()
    ids = [id(p) for p in shared + det + seg]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    names = {id(p): n for n, p in m.named_parameters()}
    assert {names[id(p)].split('.')[0] for p in shared} == {'conv_input', 'down', 'enc'}
    assert {names[id(p)].split('.')[0] for p in seg} == {'up', 'dec', 'final'}
    d = _model('det')
    assert all(p.requires_grad == (not n.startswith(('up.', 'dec.', 'final.'))) for n, p in d.named_parameters())


def test_head_is_the_detection_rows(cpu_cuda):
    """Same BEV backbone and CenterHead, module for module, as MultiTaskCenterPoint builds from the detection row."""
    m, row = _model().det, _det().ROW
    assert m.size.tolist() == [188, 188, 8] and m.head.feature_map_stride == 4
    assert m.backbone_2d.num_bev_features == 256 and tuple(m.compress[0].weight.shape).count(256) == 1
    assert m.head.model_cfg == row.MODEL.DENSE_HEAD and m.head.class_names == ['Car', 'Pedestrian', 'Cyclist']
    assert np.allclose(m.head.point_cloud_range, [-75.2, -75.2, -2, 75.2, 75.2, 4])
    assert sum(p.numel() for p in m.backbone_2d.parameters()) + sum(p.numel() for p in m.head.parameters()) > 1.4e6


@data
def test_heatmap_peaks_lie_on_their_objects(cpu_cuda):
    """CenterHead's targets for real augmented samples: the peaks are the 0.4 m cells of the box centres in the detector's
    frame, padding draws nothing, and no label is negative."""
    from pcseg.multitask.seg_boxes import collate_boxes
    ours, _ = _train()
    head = _model().det.head
    np.random.seed(0)
    batch = collate_boxes([ours[i] for i in (0, 1500, 3000)])
    gt = batch['gt_boxes']
    assert (gt[..., 7] >= 0).all() and gt[..., 7].max() <= 3
    t = head.assign_targets(gt.clone(), feature_map_size=torch.Size([376, 376]))
    for b in range(3):
        g = gt[b][gt[b, :, 7] > 0]
        assert int(t['masks'][0][b].sum()) == len(g)
        for c in range(3):
            want = ((g[g[:, 7] == c + 1][:, :2] + 75.2) / 0.4).floor().clamp(0, 375).int()    # a centre outside: the edge cell
            peaks = (t['heatmaps'][0][b, c] == 1).nonzero().flip(1)
            assert {tuple(x) for x in want.tolist()} == {tuple(x) for x in peaks.tolist()}, (b, c)


def _gpu_batch(ds, idx, seed=0):
    from pcseg.engine import to_device
    from pcseg.multitask.seg_boxes import collate_boxes
    from pcseg.multitask.spunet_det import KEYS
    np.random.seed(seed)
    b = collate_boxes([ds[i] for i in idx])
    return b, to_device(b, torch.device('cuda'), KEYS)


@gpu
@data
def test_gpu_segmentation_path_is_spunets():
    """Same weights: the joint model's class scores equal SpUNet's, in training under autocast and in evaluation. The GPU
    adds in no fixed order, so two passes of SpUNet itself differ (by up to 0.12 in half precision): that is the measure."""
    import train_seg
    ours, _ = _train()
    _, b = _gpu_batch(ours, (0, 2000))
    torch.manual_seed(666)
    ref, m = train_seg.build_model(_cfg(), 17).cuda(), _model().cuda()
    own = m.state_dict()
    assert all(torch.equal(v, own[k]) for k, v in ref.state_dict().items())
    far = lambda p, q: float((p.float() - q.float()).abs().max())                                         # noqa: E731
    ref.train(), m.train()
    for half in (False, True):                 # full precision is the strict comparison; half precision is what the rows run
        with torch.autocast('cuda', enabled=half):
            x, y = [ref(b) for _ in range(4)], m(b, detect=True)
        noise, diff = max(far(x[0], v) for v in x[1:]), min(far(v, y['logits']) for v in x)
        print('training, half precision %s: SpUNet against itself %.2g, the joint model against SpUNet %.2g' % (half, noise, diff))
        assert diff <= max(2 * noise, 1e-3) and (half or noise < 0.05) and torch.isfinite(y['det'])
    y['det'].backward()
    assert all((p.grad is not None) == (not n.startswith(('up.', 'dec.', 'final.'))) for n, p in m.named_parameters())
    m.load_state_dict(ref.state_dict(), strict=False)               # the same number of updates of the running statistics
    ref.eval(), m.eval()
    with torch.no_grad():
        x = [ref(b) for _ in range(4)]
        noise, diff = max(far(x[0], v) for v in x[1:]), min(far(v, m(b)) for v in x)
        print('evaluation: SpUNet against itself %.2g, the joint model against SpUNet %.2g' % (noise, diff))
        assert diff <= max(2 * noise, 1e-3) and noise < 0.05
        out = m(b, detect=True)
    assert len(out['boxes']) == 2 and set(out['boxes'][0]) == {'pred_boxes', 'pred_scores', 'pred_labels'}


@gpu
@data
def test_gpu_two_frames_are_learned_and_decoded_where_they_are():
    """The whole chain on two fixed augmented frames: after 300 steps of the detection loss the evaluation path puts a box
    on the objects, in the CLOUD's frame. A wrong BEV shift, axis order or cell would leave the boxes beside them."""
    from pcseg.multitask.spunet_det import SpUNetDetector  # noqa: F401
    ours, _ = _train()
    raw, b = _gpu_batch(ours, (100, 2100), seed=3)
    m = _model('det').cuda()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-3)
    m.train()
    first = last = None
    for k in range(300):
        loss = m(b, detect=True)['det']
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10)
        opt.step()
        first = float(loss) if first is None else first
        last = float(loss)
    # batch statistics, as trained: 300 steps at momentum 0.01 leave the running ones behind
    for x in m.modules():
        if isinstance(x, torch.nn.modules.batchnorm._BatchNorm):
            x.momentum = None
            x.reset_running_stats()
    with torch.no_grad():
        for _ in range(4):
            m(b, detect=True)
    m.eval()
    with torch.no_grad():
        out = m(b, detect=True)['boxes']
    hit = total = 0
    errs = []
    for k in range(2):
        g = raw['gt_boxes'][k]
        g = g[g[:, 7] == 1]
        world = g[:, :3] + raw['bev_shift'][k]
        inside = (g[:, :2].abs() < 74).all(1)
        p = out[k]
        q = p['pred_boxes'][(p['pred_labels'] == 1) & (p['pred_scores'] > 0.3)].cpu()
        d = torch.cdist(world[inside], q[:, :3])
        near = d.min(1)
        ok = near.values < 0.3
        hit, total = hit + int(ok.sum()), total + int(inside.sum())
        errs.append((q[near.indices[ok], :3] - world[inside][ok]).numpy().mean(0))
    errs = np.stack(errs)
    print('loss %.1f -> %.2f; %d of %d cars; mean error per frame %s m; shifts %s'
          % (first, last, hit, total, errs.round(3).tolist(), raw['bev_shift'].tolist()))
    # per frame, against its own shift: the two frames' shifts differ by 0.2 / 0.7 / 0.4 m, so a dropped or swapped one shows.
    # The height of an object varies from run to run (0.02 to 0.11 m over three runs, either sign); x and y do not.
    assert total > 10 and hit / total > 0.8
    assert np.abs(errs[:, :2]).max() < 0.1 and np.abs(errs[:, 2]).max() < 0.25
    assert float((raw['bev_shift'][0] - raw['bev_shift'][1]).abs().min()) > 0.19 and float(raw['bev_shift'].abs().max(0).values[2]) > 0.3
