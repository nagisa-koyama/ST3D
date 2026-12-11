"""The multi-task PandaSet dataset (experiments_md 20261211_01): the detection side is ST3D's loader bit for bit, the
label column follows its point through every augmentation, and no network input holds a label. Skipped without data."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
DATA = '/home/koyama/data/pandaset'
pytestmark = pytest.mark.skipif(not os.path.isdir(DATA), reason='PandaSet absent')
CFG = 'cfgs/pcseg/mtl/p64-gt-%s.yaml'


class _Log:
    def info(self, *a, **k):
        pass
    warning = info


def _cfg(name):
    import train_mtl
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return train_mtl.load_cfg(CFG % name)
    finally:
        os.chdir(cwd)


def _dataset(cfg, key='DATA_CONFIG', training=True, cls=None):
    from pcseg.multitask.dataset import PandasetMultiTask
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        ds = (cls or PandasetMultiTask)(dataset_cfg=cfg[key], class_names=cfg.CLASS_NAMES, training=training,
                                        root_path=DATA, logger=_Log(), model_ontology=cfg.ONTOLOGY)
    finally:
        os.chdir(cwd)
    for i in ds.pandaset_infos:                    # the infos bake the container path /root/ST3D/data
        for k in ('lidar_path', 'cuboids_path'):
            i[k] = i[k].replace('/root/ST3D/data/pandaset', DATA)
    return ds


def _draw(ds, i):
    np.random.seed(1000 + i)
    return ds[i]


def _frames(ds, n=42):
    return np.linspace(0, len(ds) - 1, num=n).round().astype(int).tolist()


@pytest.mark.parametrize('name', ['det-xyz', 'joint-xyz'])
def test_detection_side_is_st3d_bit_for_bit(name):
    """bug_prevention_checklist rule 8, >= 40 augmented training frames: points, voxels and boxes."""
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    cfg = _cfg(name)
    ours, ref = _dataset(cfg), _dataset(cfg, cls=PandasetDataset)
    assert len(ours) == len(ref) == 4880
    for i in _frames(ref):
        a, b = _draw(ours, i), _draw(ref, i)
        assert a['voxels'].shape[-1] == a['points'].shape[-1] == 3
        for k in ('points', 'voxels', 'voxel_coords', 'voxel_num_points', 'gt_boxes'):
            assert np.array_equal(a[k], b[k]), '%s frame %d' % (k, i)
        assert set(a) - set(b) == (set() if name == 'det-xyz' else {'seg_voxel_label'})


def test_label_follows_its_point_through_the_augmentation():
    """The label is replaced by a function of the point's own intensity, which the augmentation never changes: after
    flip, rotation, scaling, object scaling, range crop, shuffle and voxelisation the two must still agree."""
    from pcseg.multitask.dataset import PandasetMultiTask

    class Marked(PandasetMultiTask):
        def _get_lidar_points(self, info, pose):
            p = super()._get_lidar_points(info, pose)
            p[:, 4] = np.rint(p[:, 3] * 255) % 17
            return p

    cfg = _cfg('joint-map')
    cfg.DATA_CONFIG.pop('FACTOR_SWAP')
    ds = _dataset(cfg, cls=Marked)
    for i in _frames(ds, 12):
        s = _draw(ds, i)
        assert s['voxels'].shape[-1] == 4
        want = np.rint(s['voxels'][:, 0, 3] * 255).astype(int) % 17
        assert np.array_equal(s['seg_voxel_label'], want)
        assert len(np.unique(want)) > 5


def test_labels_and_boxes_agree_after_augmentation():
    """Real labels against the augmented boxes: nearly every labelled voxel in a Car box is a car (or a pickup, which
    ScaLR's map calls a truck), and every class the box set holds is found."""
    from pcseg.multitask.engine import target_dump
    rows = target_dump(_dataset(_cfg('joint-xyz')), n_frames=12)
    car = [r['inside_boxes']['Car'] for r in rows if r.get('inside_boxes', {}).get('Car', {}).get('labelled_voxels')]
    assert len(car) >= 6
    assert sum(c['matching'] for c in car) > 0.9 * sum(c['labelled_voxels'] for c in car)


def test_unlabelled_sequence_is_ignored_everywhere():
    from pcseg import IGNORE
    ds = _dataset(_cfg('joint-xyz'))
    seqs = {i['sequence'] for i in ds.pandaset_infos}
    assert len(ds.labelled) == 45 and len(seqs) == 61
    i = next(k for k, info in enumerate(ds.pandaset_infos) if info['sequence'] not in ds.labelled)
    s = _draw(ds, i)
    assert (s['seg_voxel_label'] == IGNORE).all() and len(s['gt_boxes']) >= 0


def test_eval_labels_and_point_to_voxel_map():
    """Both evaluation clouds: labels equal read_frame's inside the x, y range; every point of the grid finds the voxel
    that holds it."""
    from pcseg.class_map import build_class_map
    from pcseg.pandaset_seg import read_frame
    cm, n_out = build_class_map('pandaset_scalr17'), 0
    for key, dev in (('DATA_CONFIG', 0), ('DATA_CONFIG_TAR', 1)):
        ds = _dataset(_cfg('joint-map'), key=key, training=False)
        assert ds.factor_ops is None and ds.device == dev
        r = ds.point_cloud_range
        for i in _frames(ds, 40):
            info, s = ds.pandaset_infos[i], ds[i]
            if info['sequence'] not in ds.labelled:
                continue
            pts, raw, _ = read_frame(DATA + '/dataset', info['sequence'], info['frame_idx'], dev, ds._get_pose(info))
            xyz = pts[:, :3] + ds.shift
            m = ((xyz[:, 0] >= r[0]) & (xyz[:, 0] <= r[3]) & (xyz[:, 1] >= r[1]) & (xyz[:, 1] <= r[4]))
            kept, lab, pv = s['points'], s['seg_point_label'], s['seg_point_voxel']
            assert np.array_equal(kept[:, :3], xyz[m]) and np.array_equal(lab, cm(raw)[m])
            # ST3D's range mask cuts x and y only: a point above or below the grid stays in `points` without a voxel,
            # and those are the only points without one.
            vs = np.asarray(ds.voxel_size)
            z = kept[:, 2]
            out = (z < r[2]) | (z >= r[5]) | (kept[:, :2] >= r[3:5]).any(1)
            assert np.array_equal(pv < 0, out), '%s: %d points differ' % (info['sequence'], ((pv < 0) != out).sum())
            n_out += int(out.sum())
            lo = np.asarray(r[:3]) + s['voxel_coords'][pv[~out]][:, ::-1] * vs
            d = kept[~out, :3] - lo
            assert d.min() > -1e-3 and (d - vs).max() < 1e-3
    assert n_out > 0


def test_point_just_below_the_range_has_no_voxel():
    """spconv floors: a point less than one voxel below the lower bound is dropped, also when voxel 0 is occupied. (An
    integer cast gave it voxel 0's prediction; found 2026-12-11 on 4 of 4.1 M points.)"""
    from pcdet.datasets.processor.data_processor import VoxelGeneratorWrapper
    from pcseg.multitask.dataset import points_to_voxels
    r, vs = np.array([-75.2, -75.2, -2, 75.2, 75.2, 4], dtype=np.float32), [0.1, 0.1, 0.15]
    p = np.array([[1.05, 2.05, -2.1], [1.05, 2.05, -1.9], [5.05, 5.05, 3.99], [5.05, 5.05, 4.01], [-75.25, 2.05, 0.1]],
                 dtype=np.float32)
    _, coords, n = VoxelGeneratorWrapper(vs, r, 3, 10, 100).generate(p)
    assert n.tolist() == [1, 1]
    assert points_to_voxels(p, coords, r, vs, [1504, 1504, 40]).tolist() == [-1, 0, 1, -1, -1]


def test_mapped_intensity_equals_the_segmentation_rows():
    from pcseg.pandaset_seg import PandasetSeg
    cfg = _cfg('joint-map')
    ds = _dataset(cfg)
    seqs = sorted(ds.labelled)[:8]
    seg = PandasetSeg({'ROOT': DATA + '/dataset', 'SEQUENCES': seqs, 'LIDAR_DEVICE': 0, 'SHIFT_COOR': [0.0, 0.0, 0.30],
                       'CLASS_MAP': 'pandaset_scalr17', 'GRID_SIZE': 0.05,
                       'FACTOR_OPS': dict(cfg.DATA_CONFIG.FACTOR_SWAP)}, True)
    index = {(i['sequence'], int(i['frame_idx'])): i for i in ds.pandaset_infos}
    changed = 0
    for s in seqs:
        for f in (0, 20, 40, 60, 79):
            info = index[(s, f)]
            p = ds._get_lidar_points(info, ds._get_pose(info))
            coord, inten, lab, _ = seg.load(seg.frames.index((s, f)))
            assert np.array_equal(p[:, 3], inten[:, 0]) and np.array_equal(p[:, 4].astype(int), lab)
            changed += int((np.abs(p[:, 3] * 255 - np.rint(p[:, 3] * 255)) > 1e-3).sum())
    assert changed > 0


def test_collate_offsets_and_types():
    ds = _dataset(_cfg('joint-map'), key='DATA_CONFIG_TAR', training=False)
    idx = [k for k, i in enumerate(ds.pandaset_infos) if i['sequence'] in ds.labelled][:2]
    a, b = ds[idx[0]], ds[idx[1]]
    n = len(a['voxels'])
    out = ds.collate_batch([dict(a), dict(b)])
    assert all(out[k].dtype == torch.long for k in ('seg_voxel_label', 'seg_point_label', 'seg_point_voxel'))
    pv = out['seg_point_voxel'].numpy()
    vb = b['seg_point_voxel']
    assert np.array_equal(pv[len(a['points']):], np.where(vb >= 0, vb + n, -1)) and (vb < 0).any()
    assert np.array_equal(out['voxel_coords'][pv[pv >= 0], 0], out['points'][pv >= 0, 0])          # same frame
    assert len(out['seg_voxel_label']) == len(out['voxels'])


def _outputs_through_a_copied_batch(batch, voxel_classes):
    """MultiTaskCenterPoint's evaluation forward on a COPY of the batch dict, which is what DDP hands the module: on two
    GPUs the segmentation of 39530 / 39532 was written into that copy and no point was scored."""
    from pcseg.multitask.model import MultiTaskCenterPoint
    net = MultiTaskCenterPoint.__new__(MultiTaskCenterPoint)
    torch.nn.Module.__init__(net)
    net.module_list, net.occ_head = [], None
    net.seg_head = lambda b: torch.nn.functional.one_hot(voxel_classes, int(voxel_classes.max()) + 1).float()
    net.post_processing = lambda b: ([{'pred_boxes': torch.zeros(0, 7)}], {})
    net.eval()
    return net.forward(dict(batch))[0]


def test_scoring_hook_counts_points():
    """A perfect voxel prediction: every point whose voxel is pure is right, ignored points never count."""
    ds = _dataset(_cfg('joint-map'), key='DATA_CONFIG_TAR', training=False)
    k = next(k for k, i in enumerate(ds.pandaset_infos) if i['sequence'] in ds.labelled)
    out = ds.collate_batch([ds[k]])
    pred = out['seg_voxel_label'].clamp_min(0)
    batch = {'seg_point_voxel': out['seg_point_voxel'], 'seg_point_label':
             out['seg_point_label'], 'points': torch.from_numpy(out['points']), 'frame_id': [0]}
    outputs = _outputs_through_a_copied_batch(batch, pred)
    assert 'seg_voxel_pred' not in batch
    with pytest.raises(RuntimeError, match='no segmentation to score'):
        ds.generate_prediction_dicts(batch, [{}], ds.class_names)
    import pcdet.datasets.pandaset.pandaset_dataset as pd_mod
    orig = pd_mod.PandasetDataset.generate_prediction_dicts
    pd_mod.PandasetDataset.generate_prediction_dicts = lambda *a, **kw: []
    try:
        ds.generate_prediction_dicts(batch, outputs, ds.class_names)
    finally:
        pd_mod.PandasetDataset.generate_prediction_dicts = orig
    m = ds.seg_matrix['point'].mat
    ok = out['seg_point_voxel'] >= 0
    assert m.sum() == int(((out['seg_point_label'] >= 0) & ok).sum())
    assert ds.seg_points_without_voxel == int((~ok).sum()) > 0
    assert np.trace(m) > 0.93 * m.sum()
    assert 0.97 * m.sum() < ds.seg_matrix['cone'].mat.sum() <= m.sum()              # PandarGT sees the cone only


def test_rejects_what_it_cannot_follow():
    cfg = _cfg('joint-map')
    cfg.DATA_CONFIG.MAX_SWEEPS = 4
    with pytest.raises(ValueError, match='MAX_SWEEPS'):
        _dataset(cfg)
    cfg = _cfg('det-xyz')
    cfg.DATA_CONFIG.FACTOR_SWAP = dict(_cfg('det-map').DATA_CONFIG.FACTOR_SWAP)
    with pytest.raises(ValueError, match='does not read intensity'):
        _dataset(cfg)


def test_subset_evaluation_pairs_with_its_own_infos(monkeypatch):
    """--subset scores 16 frames: the metric reads every info, so the dataset must hold those 16 alone (39448 failed on
    16 predictions against 1,600 frames). Training keeps its infos: the loader's Subset does the cut."""
    import train_mtl
    monkeypatch.chdir(ROOT / 'tools')
    args = train_mtl.parse_args(['--cfg_file', 'x', '--batch_size', '2', '--subset'])
    cfg = _cfg('joint-xyz')
    ds, loader, _ = train_mtl.build_loader(cfg, 'DATA_CONFIG_TAR', 2, False, 0, _Log(), False, args)
    assert len(ds.pandaset_infos) == len(ds) == len(loader.dataset) == 16
    ds, loader, _ = train_mtl.build_loader(cfg, 'DATA_CONFIG', 2, False, 0, _Log(), True, args)
    assert len(ds) == 4880 and len(loader.dataset) == 16
