"""The joint and segmentation-only twins of the cross-task factor rows (experiments_md 20261213_01).

Configs: a joint row is its detection-only row (20261212_03) plus the segmentation task of 20261211_01, and a
segmentation-only row is its joint row plus MODEL.SEG_ONLY. Data: under every swap, the joint loader's points AND labels
are the segmentation rows' (S3); the identity swap changes no training sample, labels included; labels still sit on
their boxes after a swap and the augmentation. Model (GPU): the segmentation-only row starts from the joint row's
weights and random state, trains the trunk with the joint row's segmentation loss alone, never moves the detector, and
predicts what the joint row's decoder predicts. Data checks skip without PandaSet, model checks without a GPU."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT))
import train_mtl  # noqa: E402

DATA = '/home/koyama/data/pandaset'
data = pytest.mark.skipif(not os.path.isdir(DATA), reason='PandaSet absent')
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='spconv and CenterHead need a GPU')
X = 'cfgs/pcseg/xtask/%s.yaml'
ROWS = ('p1x-gt', 'p1x-gt-a1-density', 'p1x-gt-a2-intensity', 'p1x-gt-b0-identity', 'p1x-gt-b1-lines',
        'p1x-64', 'p1x-64-a3-cone', 'p1x-64-a4-intensity')
SEG_KEYS = {'DATA_CONFIG.SEG.CLASS_MAP', 'DATA_CONFIG_TAR.SEG.CLASS_MAP', 'MODEL.SEG_HEAD.CHANNELS',
            'MODEL.SEG_HEAD.BLOCKS'}


def _in_tools(fn):
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return fn()
    finally:
        os.chdir(cwd)


def _cfg(name):
    return _in_tools(lambda: train_mtl.load_cfg(X % name))


def _diff(a, b):
    from test_pcseg_xtask_detection_swaps import _diff as d
    return d(a, b)


# --- configs ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('row', ROWS)
def test_a_joint_row_is_its_detection_row_plus_the_segmentation_task(row):
    j, d = _cfg(row + '-joint'), _cfg(row)
    assert _diff(j, d) == SEG_KEYS
    ref = _in_tools(lambda: train_mtl.load_cfg('cfgs/pcseg/mtl/p64-gt-joint-map.yaml'))
    assert j.MODEL.SEG_HEAD == ref.MODEL.SEG_HEAD and j.DATA_CONFIG.SEG == ref.DATA_CONFIG.SEG
    assert j.MTL.GRADIENT == 'sum' and j.MTL.SEG_WEIGHT == 1.0 and not j.MODEL.get('SEG_ONLY', False)


@pytest.mark.parametrize('row', ROWS)
def test_a_segmentation_only_row_is_its_joint_row_plus_seg_only(row):
    s, j = _cfg(row + '-segonly'), _cfg(row + '-joint')
    assert _diff(s, j) == {'MODEL.SEG_ONLY'} and s.MODEL.SEG_ONLY is True


@pytest.mark.parametrize('task', ['joint', 'segonly'])
def test_the_cross_configs_change_the_scored_sensor_only(task):
    for ref, cross, dev in (('p1x-64', 'p1x-64-%s-on-gt', 1), ('p1x-gt', 'p1x-gt-%s-on-64', 0)):
        a, b = _cfg(cross % task), _cfg('%s-%s' % (ref, task))
        assert _diff(a, b) == {'DATA_CONFIG_TAR.LIDAR_DEVICE'} and a.DATA_CONFIG_TAR.LIDAR_DEVICE == dev


@pytest.mark.parametrize('edit, msg', [
    (lambda c: (c.MODEL.pop('SEG_HEAD'), c.DATA_CONFIG.pop('SEG'), c.DATA_CONFIG_TAR.pop('SEG')), 'needs MODEL.SEG_HEAD'),
    (lambda c: c.MTL.update(GRADIENT='pcgrad'), 'trains one task')])
def test_check_cfg_refuses_a_broken_segmentation_only_row(edit, msg):
    c = copy.deepcopy(_cfg('p1x-gt-segonly'))
    edit(c)
    with pytest.raises(ValueError, match=msg):
        train_mtl.check_cfg(c, 'x')


# --- data -------------------------------------------------------------------------------------------------------------

def _dataset(cfg, key='DATA_CONFIG', training=True):
    from test_pcseg_xtask_detection_swaps import _dataset as d
    return d(cfg, key, training)


@data
@pytest.mark.parametrize('row', ROWS)
def test_the_joint_loader_reads_the_segmentation_rows_points_and_labels(row):
    from pcseg.pandaset_seg import PandasetSeg
    cfg = _cfg(row + '-joint')
    ds = _dataset(cfg)
    seqs = sorted({i['sequence'] for i in ds.pandaset_infos})[::9][:5]
    seg_cfg = {'ROOT': DATA + '/dataset', 'SEQUENCES': seqs, 'LIDAR_DEVICE': int(cfg.DATA_CONFIG.LIDAR_DEVICE),
               'SHIFT_COOR': list(cfg.DATA_CONFIG.SHIFT_COOR), 'CLASS_MAP': 'pandaset_scalr17', 'GRID_SIZE': 0.05}
    if cfg.DATA_CONFIG.get('FACTOR_SWAP', None):
        seg_cfg['FACTOR_OPS'] = dict(cfg.DATA_CONFIG.FACTOR_SWAP)
    seg = PandasetSeg(seg_cfg, True)
    index = {(i['sequence'], int(i['frame_idx'])): i for i in ds.pandaset_infos}
    labelled = 0
    for s in seqs:
        for f in (1, 40, 78):
            info = index[(s, f)]
            p = ds._get_lidar_points(info, ds._get_pose(info))
            coord, inten, label, _ = seg.load(seg.frames.index((s, f)))
            assert p.shape[1] == 5 and len(p) == len(coord), (s, f)
            assert np.array_equal(p[:, :3] + ds.shift, coord) and np.array_equal(p[:, 3], inten[:, 0]), (s, f)
            assert np.array_equal(p[:, 4].astype(np.int64), label), (s, f)
            labelled += int((label >= 0).sum())
    assert labelled > 0


@data
def test_the_identity_cone_changes_no_joint_training_sample():
    """bug_prevention_checklist rule 8, with the labels: the swap key at its identity setting, 42 augmented frames."""
    ref = _dataset(_cfg('p1x-64-joint'))
    cfg = _cfg('p1x-64-a3-cone-joint')
    cfg.DATA_CONFIG.FACTOR_SWAP.CONE.FOV_DEG = 360.0
    ours = _dataset(cfg)
    for i in np.linspace(0, len(ref) - 1, num=42).round().astype(int).tolist():
        np.random.seed(1000 + i)
        a = ours[i]
        np.random.seed(1000 + i)
        b = ref[i]
        for k in ('points', 'voxels', 'voxel_coords', 'voxel_num_points', 'gt_boxes', 'seg_voxel_label'):
            assert np.array_equal(a[k], b[k]), '%s frame %d' % (k, i)


GROUND = ('road', 'road_marking', 'sidewalk', 'ground', 'driveway')    # what a box's bottom face touches


@data
@pytest.mark.parametrize('row', ['p1x-64-a3-cone', 'p1x-gt-a1-density', 'p1x-gt-b1-lines', 'p1x-gt'])
def test_labels_sit_on_their_boxes_after_the_swap_and_the_augmentation(row):
    """Target dump (rule 4), six augmented frames: of the labelled voxels inside Car boxes that are not ground, nearly all
    are car or truck (pickups are trucks in ScaLR's map); inside Pedestrian boxes most are pedestrians. Ground is left
    out because a box's bottom touches the road: on PandarGT 12 % of the voxels in Car boxes are road, with or without a
    swap (2026-12-13, 20261213_01 §4)."""
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    ds = _dataset(_cfg(row + '-joint'))
    names = ds.class_map.names
    want = {1: ('car', 'truck'), 2: ('pedestrian',)}                    # CLASS_NAMES: Car, Pedestrian, Cyclist
    assert list(ds.class_names[:2]) == ['Car', 'Pedestrian']
    tot = {k: [0, 0] for k in want}
    np.random.seed(3)
    for i in np.linspace(0, len(ds) - 1, num=6).round().astype(int).tolist():
        s = ds[i]
        lab = s['seg_voxel_label']
        xyz = torch.from_numpy(np.ascontiguousarray(s['voxels'][:, 0, :3]).astype(np.float32))
        counted = (lab >= 0) & ~np.isin(lab, [names.index(g) for g in GROUND])
        for k, ok in want.items():
            b = s['gt_boxes'][s['gt_boxes'][:, 7] == k, :7].astype(np.float32)
            if not len(b):
                continue
            inside = points_in_boxes_cpu(xyz, torch.from_numpy(b)).numpy().any(0) & counted
            tot[k][0] += int((inside & np.isin(lab, [names.index(c) for c in ok])).sum())
            tot[k][1] += int(inside.sum())
    assert tot[1][1] > 500 and tot[1][0] / tot[1][1] > 0.97, tot
    if tot[2][1] > 100:
        assert tot[2][0] / tot[2][1] > 0.8, tot


# --- model (GPU) ------------------------------------------------------------------------------------------------------

def _build(name, seed=666):
    from test_pcseg_mtl_model import _stub
    cfg = _cfg(name)
    torch.manual_seed(seed)
    return cfg, train_mtl.build_model(cfg, _stub(cfg))


def _pair():
    """The joint row and its segmentation-only twin with the joint row's weights."""
    cfg, j = _build('p1x-gt-joint')
    _, s = _build('p1x-gt-segonly')
    s.load_state_dict(j.state_dict())
    return cfg, j.cuda(), s.cuda()


@gpu
def test_gpu_seg_only_starts_where_the_joint_row_starts():
    _, j = _build('p1x-gt-joint')
    state = torch.get_rng_state()
    _, s = _build('p1x-gt-segonly')
    assert torch.equal(torch.get_rng_state(), state)
    a, b = j.state_dict(), s.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    shared, det, seg = s.parameter_split()
    assert s.seg_only and not j.seg_only
    assert all(p.requires_grad for p in shared + seg) and not any(p.requires_grad for p in det)
    assert all(p.requires_grad for p in j.parameters())


@gpu
def test_gpu_seg_only_trains_the_trunk_with_the_joint_rows_segmentation_loss_alone():
    from test_pcseg_mtl_model import _batch
    cfg, j, s = _pair()
    j.train()
    s.train()
    batch = _batch(s, cfg)                                       # labels include IGNORE (-1)
    shared, det, seg = j.parameter_split()
    lj, _, _ = j(dict(batch))
    want = torch.autograd.grad(lj['seg'], shared + seg)
    ls, tb, disp = s(dict(batch))
    assert set(ls) == {'seg'} and tb == {} and disp == {}
    assert torch.allclose(ls['seg'], lj['seg'], rtol=1e-4)
    ls['seg'].backward()
    s_shared, s_det, s_seg = s.parameter_split()
    assert all(p.grad is None for p in s_det)
    got = torch.cat([p.grad.reshape(-1) for p in s_shared + s_seg])
    ref = torch.cat([g.reshape(-1) for g in want])
    assert float((got - ref).norm() / ref.norm()) < 1e-2        # run to run 0.1-0.3 % (20261211_01 §3)


@gpu
def test_gpu_an_optimiser_step_leaves_the_detector_where_it_was():
    from test_pcseg_mtl_model import _batch
    from train_utils.optimization import build_optimizer
    cfg, s = _build('p1x-gt-segonly')
    s.cuda().train()
    opt = build_optimizer(s, cfg.OPTIMIZATION)
    shared, det, seg = s.parameter_split()
    before = [p.detach().clone() for p in det], [p.detach().clone() for p in shared]
    buffers = {k: v.clone() for k, v in s.state_dict().items() if 'running' in k and k.startswith(('backbone_2d',
                                                                                                    'dense_head'))}
    s(_batch(s, cfg))[0]['seg'].backward()
    torch.nn.utils.clip_grad_norm_(s.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
    opt.step()
    assert all(torch.equal(a, p) for a, p in zip(before[0], det))
    assert any(not torch.equal(a, p) for a, p in zip(before[1], shared))
    assert buffers and all(torch.equal(v, s.state_dict()[k]) for k, v in buffers.items())


@gpu
def test_gpu_seg_only_predicts_what_the_joint_rows_decoder_predicts():
    from test_pcseg_mtl_model import _batch
    cfg, j, s = _pair()
    j.eval()
    s.eval()
    batch = _batch(s, cfg)
    with torch.no_grad():
        pj, _ = j(dict(batch))
        ps, rs = s(dict(batch))
    assert rs == {} and len(ps) == batch['batch_size']
    assert all(len(p['pred_boxes']) == len(p['pred_scores']) == len(p['pred_labels']) == 0 for p in ps)
    a, b = pj[0]['seg_voxel_pred'], ps[0]['seg_voxel_pred']
    assert a.shape == b.shape == (len(batch['voxels']),)
    assert float((a == b).float().mean()) > 0.999


def test_a_segmentation_only_evaluation_writes_its_metrics_into_a_new_directory(tmp_path):
    """Smoke 40000 stopped at the first segmentation-only row: eval_one_epoch makes the result directory, and the
    segmentation-only path, which skips it, wrote metrics.json into a directory nobody had made."""
    from types import SimpleNamespace

    from easydict import EasyDict
    from pcseg.class_map import build_class_map
    from pcseg.multitask.dataset import PandasetMultiTask

    class _Set:
        class_map = build_class_map('pandaset_scalr17')

        def reset_seg_matrix(self):
            PandasetMultiTask.reset_seg_matrix(self)

    class _Loader(list):
        dataset = []

    class _Log:
        def info(self, *a, **k):
            pass

    model = SimpleNamespace(seg_only=True, eval=lambda: None)
    out_dir = tmp_path / 'eval' / 'epoch_115'
    out = train_mtl.evaluate(EasyDict(LOCAL_RANK=0), model, _Set(), _Loader(), 115, _Log(), 1, out_dir, None)
    assert (out_dir / 'metrics.json').exists() and 'seg_cone/points' in out and 'matrices' in out
