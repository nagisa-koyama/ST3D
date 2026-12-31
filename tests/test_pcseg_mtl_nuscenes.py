"""nuScenes' keyframes with points and boxes together (pcseg/multitask/seg_boxes.py NuScenesSegBoxes; experiments_md 20261230_02
§5.2): the segmentation side is the segmentation row's, the boxes are those of detection's nuScenes rows, both turned into
PandaSet's axes, and a predicted box goes back to the axes of ST3D's annotations. CPU only."""
import copy
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
DATA = '/home/koyama/data/nuscenes_full_v_1_0'
data = pytest.mark.skipif(not (os.path.isdir(DATA) and os.path.isdir('/home/koyama/data/nuscenes_lidarseg_v1_0')),
                          reason='nuScenes absent')
CFG = 'cfgs/pcseg/spunet-nuscenes-mtl.yaml'
_CACHE = {}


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


def _cfg():
    import train_seg
    return _in_tools(lambda: train_seg.load_cfg(CFG))


def _det():
    d = _in_tools(lambda: _entry().load_detection(_entry().DETECTION))
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        if d.BOX_ROWS.NuScenesSeg[k].DATASET == 'NuScenesDataset':
            d.BOX_ROWS.NuScenesSeg[k].DATA_PATH = DATA                       # absolute: the tests do not run from tools/
    return d


def _train():
    if 'train' not in _CACHE:
        c = _cfg()
        c.TARGET_DUMP_FRAMES = 1
        _CACHE['train'] = _in_tools(lambda: _entry().build_datasets(_det(), 'joint', c))['train']
        _CACHE['ref'] = _in_tools(lambda: __import__('train_seg').build_datasets(_cfg()))
    return _CACHE['train'], _CACHE['ref']['train']


def _val():
    if 'val' not in _CACHE:
        _CACHE['val'] = _in_tools(lambda: _entry().scoring_set(_det(), _cfg()))
    return _CACHE['val']


def _frames(ds, n=42):
    return np.linspace(0, len(ds) - 1, num=n).round().astype(int).tolist()


# --- axes ---------------------------------------------------------------------------------------------------------------

def _some_boxes(n=40):
    rng = np.random.default_rng(0)
    return np.concatenate([rng.uniform(-50, 50, (n, 2)), rng.uniform(-3, 2, (n, 1)), rng.uniform(0.5, 5, (n, 3)),
                           rng.uniform(-np.pi, np.pi, (n, 1))], 1).astype(np.float32)


def test_boxes_turn_with_the_points():
    """The corners of a turned box are the turned corners, its front face stays the front, and the way back is exact."""
    from pcdet.utils.box_utils import boxes_to_corners_3d
    from pcseg.multitask.seg_boxes import turn_boxes
    from pcseg.nuscenes_seg import turn_axes
    b = _some_boxes()
    c = np.asarray(boxes_to_corners_3d(b)).reshape(-1, 3)
    pts, out = turn_axes(c, 'x_forward').reshape(-1, 8, 3), turn_boxes(b)
    d = np.linalg.norm(pts[:, :, None] - np.asarray(boxes_to_corners_3d(out)).reshape(-1, 8, 3)[:, None], axis=-1)
    assert d.min(2).max() < 1e-4 and d.min(1).max() < 1e-4
    front = pts[:, [0, 1, 4, 5]].mean(1) - pts.mean(1)
    assert ((front[:, :2] * np.stack([np.cos(out[:, 6]), np.sin(out[:, 6])], 1)).sum(1) > 0).all()
    assert np.abs(turn_boxes(out, back=True) - b).max() < 1e-5 and np.array_equal(b, _some_boxes())
    t = torch.from_numpy(out)
    assert np.allclose(turn_boxes(t, back=True).numpy(), b, atol=1e-5) and torch.equal(t, torch.from_numpy(out))


# --- samples ------------------------------------------------------------------------------------------------------------

@data
def test_segmentation_sample_is_the_segmentation_rows():
    """bug_prevention_checklist rule 8, 42 augmented training frames: every key, and the random state afterwards."""
    ours, ref = _train()
    assert ours.frames == ref.frames and len(ref) == 28130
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
def test_boxes_are_those_of_detections_rows():
    """42 frames without augmentation, against NuScenesDataset's own training samples turned into our axes: classes, boxes,
    order, both zero-point filters and the range filter. The row's data block is untouched but for the augmentation."""
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    from pcseg.multitask.seg_boxes import turn_boxes
    ours, _ = _train()
    row = _det().BOX_ROWS.NuScenesSeg
    d = copy.deepcopy(row.DATA_CONFIG_TAR)
    d.DATA_AUGMENTOR.DISABLE_AUG_LIST = [a.NAME for a in d.DATA_AUGMENTOR.AUG_CONFIG_LIST]
    ref = _in_tools(lambda: NuScenesDataset(dataset_cfg=d, class_names=list(row.CLASS_NAMES), training=True, logger=_Log(),
                                            model_ontology=row.ONTOLOGY))
    index = {str(i['lidar_path']): k for k, i in enumerate(ref.infos)}
    aug, ours.aug = ours.aug, None
    seen, dropped = np.zeros(4, int), 0
    try:
        for i in _frames(ours):
            s = ours[i]
            got = s['gt_boxes'].copy()
            got[:, :3] += s['bev_shift']
            k = index[ours.frames[i][1]]
            want = turn_boxes(ref[k]['gt_boxes'])
            assert got.shape == want.shape, (i, got.shape, want.shape)
            d = got - want
            d[:, 6] -= 2 * np.pi * np.round(d[:, 6] / (2 * np.pi))
            assert np.abs(d).max(initial=0) < 2e-5, i
            seen += np.bincount(want[:, 7].astype(int), minlength=4)
            dropped += int((np.asarray(ref.infos[k]['num_lidar_pts']) == 0).sum())
    finally:
        ours.aug = aug
    assert seen[0] == 0 and seen[1] > 200 and seen[2] > 50 and seen[3] > 0 and dropped > 10, (seen, dropped)


@data
def test_points_lie_in_the_boxes_of_their_class():
    """Augmented samples: inside a class's boxes the point labels are that class's. Boxes and points go through different
    turns and augmentations, and carry labels of two annotations, so a wrong axis or sign empties the boxes."""
    from pcseg.multitask.spunet_det import boxes_dump
    ours, _ = _train()
    rows = boxes_dump(ours, n_frames=24)
    for c, least in (('Car', 2000), ('Pedestrian', 100)):
        ok, n = (sum(r[c].get(k, 0) for r in rows) for k in ('matching', 'labelled_voxels'))
        print(c, ok, n)
        assert n > least and ok / n > 0.9, (c, ok, n)
    for i in _frames(ours, 12):
        np.random.seed(i)
        s = ours[i]
        rel = s['feat'][:, :3] - s['bev_shift'] - (ours.range[:3] + 0.8 * (s['grid_coord'] // 16 - s['bev_cell0']))
        assert rel.min() > -1e-3 and rel.max() < 0.8 + 1e-3 and np.abs(s['bev_shift']).max() <= 0.4 + 1e-5, i


@data
def test_ground_lies_where_the_detection_range_expects_it():
    """The detection range is -2 to 4 m about a ground at zero (SHIFT_COOR): with G0's unshifted clouds half the ground and
    the lower part of every car would be cut."""
    from pcseg.nuscenes_seg import read_frame
    ours, _ = _train()
    z = []
    for i in _frames(ours, 20):
        coord, _, _, _ = ours.load(i)
        raw = read_frame(ours.root, ours.lidarseg_root, *ours.frames[i][1:3])[1]
        z.append(np.median(coord[raw == 24][:, 2]))                           # lidarseg 24: driveable surface
    assert abs(np.median(z)) < 0.15, z


# --- targets ------------------------------------------------------------------------------------------------------------

@data
def test_heatmap_peaks_lie_on_their_objects(monkeypatch):
    """CenterHead's targets for real augmented samples (bug_prevention_checklist rule 4): the peaks are the 0.4 m cells of the
    box centres in the detector's frame, padding draws nothing, and no label is negative."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)
    from pcseg.multitask.seg_boxes import collate_boxes
    ours, _ = _train()
    head = _entry().build_model(_det(), 'joint', _cfg(), 16).det.head
    np.random.seed(0)
    batch = collate_boxes([ours[i] for i in (0, 9000, 20000)])
    gt = batch['gt_boxes']
    assert (gt[..., 7] >= 0).all() and gt[..., 7].max() <= 3 and batch['segment'].max() < 16
    t = head.assign_targets(gt.clone(), feature_map_size=torch.Size([376, 376]))
    total = 0
    for b in range(3):
        g = gt[b][gt[b, :, 7] > 0]
        assert int(t['masks'][0][b].sum()) == len(g)
        total += len(g)
        for c in range(3):
            want = ((g[g[:, 7] == c + 1][:, :2] + 75.2) / 0.4).floor().clamp(0, 375).int()
            peaks = (t['heatmaps'][0][b, c] == 1).nonzero().flip(1)
            assert {tuple(x) for x in want.tolist()} == {tuple(x) for x in peaks.tolist()}, (b, c)
    assert total > 20


# --- scoring ------------------------------------------------------------------------------------------------------------

@data
def test_a_perfect_prediction_reaches_the_metric_as_the_annotation():
    """The scoring set reads val's 6,019 keyframes in the order of the metric's records. A frame's own boxes, handed over as the
    network's predictions, come out of box_annos in the axes and at the height of ST3D's annotations."""
    from pcseg.multitask.seg_boxes import turn_boxes
    from pcseg.multitask.spunet_det import box_annos
    ds = _val()
    keys = ds.keys()
    assert len(ds) == len(ds.boxes.infos) == len(set(keys)) == 6019 and ds.factor_ops is None
    assert [str(i['lidar_path']) for i in ds.boxes.infos] == [f[1] for f in ds.frames]
    for i in _frames(ds, 40):
        info = ds.boxes.infos[i]
        car = info['gt_names'] == 'car'
        p = turn_boxes(info['gt_boxes'][car, :7].astype(np.float32))
        p[:, :3] += ds.shift
        out = box_annos(ds, [keys[i]], [{'pred_boxes': torch.from_numpy(p), 'pred_scores': torch.ones(len(p)),
                                         'pred_labels': torch.ones(len(p), dtype=torch.long)}])[0]
        assert out['frame_id'] == keys[i] and len(out['name']) == car.sum() and set(out['name']) <= {'Car'}
        d = out['boxes_lidar'] - info['gt_boxes'][car, :7]
        assert np.abs(d).max(initial=0) < 1e-4, i


@data
@pytest.mark.parametrize('turned_back', [True, False])
def test_the_metric_on_perfect_predictions(monkeypatch, turned_back):
    """The official evaluator (its IoU kernel on CPU) end to end on two scenes: a network that predicts every annotation in our
    axes scores 100 AP. Left in our axes, the same boxes score next to nothing, so the turn cannot be lost unseen."""
    from tools.analysis import kitti_eval_cpu
    from pcdet.datasets.kitti import kitti_object_eval_python as package
    from pcseg.multitask.seg_boxes import turn_boxes
    from pcseg.multitask.spunet_det import box_annos, box_metrics
    official = kitti_eval_cpu.load_official_eval()
    monkeypatch.setitem(sys.modules, package.__name__ + '.eval', official)
    monkeypatch.setattr(package, 'eval', official, raising=False)
    c = _cfg()
    c.DATA.SCENES = {'train': ['scene-0001'], 'val': ['scene-0012', 'scene-0003']}
    c.DATA.EXPECT_SEQUENCES = {'train': 1, 'val': 2}
    ds = _in_tools(lambda: _entry().scoring_set(_det(), c))
    if not turned_back:
        ds.to_box_frame = lambda b: b
    label = {'car': 1, 'pedestrian': 2, 'bicycle': 3, 'motorcycle': 3}       # the metric counts motorcycles as Cyclist
    annos = []
    for key, info in zip(ds.keys(), ds.boxes.infos):
        m = np.isin(info['gt_names'], list(label))
        p = turn_boxes(info['gt_boxes'][m, :7].astype(np.float32))
        p[:, :3] += ds.shift
        annos += box_annos(ds, [key], [{'pred_boxes': torch.from_numpy(p), 'pred_scores': torch.linspace(0.9, 0.5, len(p)),
                                        'pred_labels': torch.tensor([label[n] for n in info['gt_names'][m]], dtype=torch.long)}])
    ap = box_metrics(ds.boxes, annos, (60.0, 0.0))['all'][1]
    got = [float(ap[k]) for k in ('Car_3d/easy_R40', 'Car_bev/easy_R40', 'Pedestrian_3d/easy_R40')]
    print(turned_back, got)
    assert min(got) > 99 if turned_back else max(got) < 10


@data
def test_scoring_sample_is_the_segmentation_rows():
    _train()
    ds, ref = _val(), _CACHE['ref']['val']
    assert ds.frames == ref.frames
    for i in (0, 3000, 6018):
        a, b = ds[i], ref[i]
        assert 'gt_boxes' not in a and set(a) - set(b) == {'bev_cell0', 'bev_shift'}
        for k in b:
            assert np.array_equal(a[k], b[k]), (i, k)


# --- the loader's edges -------------------------------------------------------------------------------------------------

@data
def test_the_dataset_reaches_spawned_workers():
    """Spawned workers get a pickled copy: the same sample, and without the ten sweeps a frame of the stored infos."""
    ours, _ = _train()
    s = pickle.dumps(ours)
    assert len(s) < 150e6 and set(ours.boxes.infos[0]) == {'token', 'lidar_path', 'gt_boxes', 'gt_names', 'num_lidar_pts'}
    again = pickle.loads(s)
    np.random.seed(1)
    a = ours[77]
    np.random.seed(1)
    b = again[77]
    assert all(np.array_equal(a[k], b[k]) for k in a)


@data
def test_a_smokes_scenes_keep_the_order():
    c = _cfg()
    c.DATA.SCENES = {'train': ['scene-0001'], 'val': ['scene-0012', 'scene-0003']}
    c.DATA.EXPECT_SEQUENCES = {'train': 1, 'val': 2}
    ds = _in_tools(lambda: _entry().scoring_set(_det(), c))
    assert 0 < len(ds) == len(ds.boxes.infos) < 100 and [str(i['lidar_path']) for i in ds.boxes.infos] == [f[1] for f in ds.frames]


def test_config_and_what_it_refuses():
    import train_seg
    m, c = _entry(), _cfg()
    g0 = _in_tools(lambda: train_seg.load_cfg('cfgs/pcseg/spunet-nuscenes.yaml'))
    for x in (c, g0):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert c.DATA.pop('AXES') == 'x_forward' and c.DATA.pop('SHIFT_COOR') == [0.0, 0.0, 1.75]
    g0.DATA.pop('SHIFT_COOR')
    assert c == g0                                                            # G0's recipe, nothing else
    d = _det()
    assert d.BOX_ROWS.NuScenesSeg.MODEL == d.ROW.MODEL
    c.DATA.NAME = 'SemanticKittiSeg'
    with pytest.raises(ValueError, match='PandaSet, nuScenes and Waymo only'):
        m.check_data(c)


@data
@pytest.mark.parametrize('key, value, match', [('AXES', None, 'x_forward'), ('SHIFT_COOR', [0.0, 0.0, 0.0], 'SHIFT_COOR')])
def test_other_axes_or_another_height_raise(key, value, match):
    c = _cfg()
    c.DATA[key] = value
    with pytest.raises(ValueError, match=match):
        _in_tools(lambda: _entry().scoring_set(_det(), c))


def test_two_configs_of_different_heads_raise(monkeypatch):
    import pcdet.config as pc
    m, load = _entry(), pc.cfg_from_yaml_file

    def other(path, cfg):
        out = load(path, cfg)
        if 'sourceonly-pandaset' in str(path):
            out.CLASS_NAMES = ['Car']
        return out
    monkeypatch.setattr(pc, 'cfg_from_yaml_file', other)
    with pytest.raises(ValueError, match='CLASS_NAMES'):
        _in_tools(lambda: m.load_detection(m.DETECTION))


def test_a_nuscenes_metric_has_no_cone():
    from pcseg.multitask.spunet_det import box_metrics

    class Boxes:
        class_names = ['Car']

        def evaluation(self, annos, names, eval_metric):
            return 'text', {'n': len(annos)}
    assert box_metrics(Boxes(), [1, 2], (60.0, 0.0)) == {'all': ('text', {'n': 2})}
