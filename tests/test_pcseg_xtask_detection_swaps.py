"""The detection twins of the S3 factor swaps (experiments_md 20261212_03): the detector reads the segmentation rows'
points exactly, the configs differ from their references by the swap alone, the training set is the labelled
sequences, a box the swap empties leaves the training targets, and the identity setting changes nothing.
Skipped without data."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
DATA = '/home/koyama/data/pandaset'
pytestmark = pytest.mark.skipif(not os.path.isdir(DATA), reason='PandaSet absent')
X = 'cfgs/pcseg/xtask/%s.yaml'
# arm -> (its reference, the segmentation row whose FACTOR_SWAP it must carry)
ARMS = {'p1x-gt-a1-density': ('p1x-gt', 'spunet-p1-a1-density'),
        'p1x-gt-a2-intensity': ('p1x-gt', 'spunet-p1-a2-intensity'),
        'p1x-64-a3-cone': ('p1x-64', 'spunet-p1-a3-cone'),
        'p1x-64-a4-intensity': ('p1x-64', 'spunet-p1-a4-intensity'),
        'p1x-gt-b0-identity': ('p1x-gt', 'spunet-p1-b0-identity'),
        'p1x-gt-b1-lines': ('p1x-gt-b0-identity', 'spunet-p1-b1-lines'),
        'p1x-gt-b0d-density': ('p1x-gt-b0-identity', 'spunet-p1-b0d-identity-density'),
        # nuScenes' values on Pandar64 (20261231_04)
        **{'p1x-64-n-' + f: ('p1x-64', 'spunet-swap-p64-' + f)
           for f in ('pattern', 'count', 'density', 'intensity', 'missing', 'pitch')}}
PITCHED = 'p1x-64-n-pitch'


class _Log:
    def info(self, *a, **k):
        pass
    warning = info


def _in_tools(fn):
    cwd = os.getcwd()
    os.chdir(ROOT / 'tools')
    try:
        return fn()
    finally:
        os.chdir(cwd)


def _cfg(name):
    import train_mtl
    return _in_tools(lambda: train_mtl.load_cfg(X % name))


def _seg_cfg(name):
    import train_seg
    return _in_tools(lambda: train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name))


def _dataset(cfg, key='DATA_CONFIG', training=True):
    from pcseg.multitask.dataset import PandasetMultiTask
    ds = _in_tools(lambda: PandasetMultiTask(dataset_cfg=cfg[key], class_names=cfg.CLASS_NAMES, training=training,
                                             root_path=DATA, logger=_Log(), model_ontology=cfg.ONTOLOGY))
    for i in ds.pandaset_infos:                    # the infos bake the container path /root/ST3D/data
        for k in ('lidar_path', 'cuboids_path'):
            i[k] = i[k].replace('/root/ST3D/data/pandaset', DATA)
    return ds


def _flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, prefix + k + '.'))
        else:
            out[prefix + k] = v
    return out


META = ('TAG', '_BASE_CONFIG_', 'EXP_GROUP_PATH', 'LOCAL_RANK')   # file names, paths and the process rank


def _diff(a, b):
    fa, fb = _flat(a), _flat(b)
    return {k for k in set(fa) | set(fb)
            if fa.get(k, '<absent>') != fb.get(k, '<absent>') and k.split('.')[-1] not in META}


@pytest.mark.parametrize('arm', sorted(ARMS))
def test_an_arm_is_its_reference_plus_the_segmentation_rows_swap(arm):
    ref, seg = ARMS[arm]
    a, r = _cfg(arm), _cfg(ref)
    want = _flat(dict(_seg_cfg(seg).DATA.FACTOR_SWAP))
    got = _flat(dict(a.DATA_CONFIG.FACTOR_SWAP))
    assert got == want
    allowed = {'DATA_CONFIG.FACTOR_SWAP.' + k for k in want}
    if ref == 'p1x-gt-b0-identity':                 # b1 replaces b0's cache
        allowed |= {'DATA_CONFIG.FACTOR_SWAP.' + k for k in _flat(dict(r.DATA_CONFIG.FACTOR_SWAP))}
    assert _diff(a, r) <= allowed, _diff(a, r) - allowed


def test_the_references_are_the_detection_config_with_the_named_keys():
    def load(path):
        from easydict import EasyDict
        from pcdet.config import cfg_from_yaml_file
        c = EasyDict()
        _in_tools(lambda: cfg_from_yaml_file(path, c))
        return c
    base = load('cfgs/da-ieee-access/centerpoint-pandaset-spin2flash.yaml')
    p64, pgt = _cfg('p1x-64'), _cfg('p1x-gt')
    # the detection paper's PandaSet detector reads x, y, z; these read intensity too, the segmentation rows' input
    named = {'PCSEG_MTL', 'DATA_CONFIG.DATASET', 'DATA_CONFIG_TAR.DATASET', 'DATA_CONFIG.TRAIN_ONLY_LABELLED',
             'DATA_CONFIG_TAR.LIDAR_DEVICE', 'DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list',
             'DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list'}
    d = _diff(p64, base)
    assert {k for k in d if not k.startswith('MTL.')} <= named, d
    assert _diff(pgt, p64) == {'DATA_CONFIG.LIDAR_DEVICE', 'DATA_CONFIG_TAR.LIDAR_DEVICE'}
    assert base.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list == ['x', 'y', 'z']
    for block in (p64.DATA_CONFIG, p64.DATA_CONFIG_TAR):
        assert block.POINT_FEATURE_ENCODING.used_feature_list == ['x', 'y', 'z', 'intensity']
    for c, dev in ((p64, 0), (pgt, 1)):
        assert c.DATA_CONFIG.LIDAR_DEVICE == c.DATA_CONFIG_TAR.LIDAR_DEVICE == dev
        assert c.DATA_CONFIG_TAR.EVAL_FOV_FILTER and c.DATA_CONFIG_TAR.EVAL_FOV_DEGREE == 60.0
    for name, dev in (('p1x-64-on-gt', 1), ('p1x-gt-on-64', 0)):
        c = _cfg(name)
        assert c.DATA_CONFIG_TAR.LIDAR_DEVICE == dev and c.DATA_CONFIG.LIDAR_DEVICE == 1 - dev


@pytest.mark.parametrize('arm', sorted(ARMS))
def test_the_detector_reads_the_segmentation_rows_points(arm):
    from pcseg.pandaset_seg import PandasetSeg
    cfg = _cfg(arm)
    ds = _dataset(cfg)
    seqs = sorted({i['sequence'] for i in ds.pandaset_infos})[::9][:5]
    seg = PandasetSeg({'ROOT': DATA + '/dataset', 'SEQUENCES': seqs, 'LIDAR_DEVICE': int(cfg.DATA_CONFIG.LIDAR_DEVICE),
                       'SHIFT_COOR': list(cfg.DATA_CONFIG.SHIFT_COOR), 'CLASS_MAP': 'pandaset_scalr17',
                       'GRID_SIZE': 0.05, 'FACTOR_OPS': dict(cfg.DATA_CONFIG.FACTOR_SWAP)}, True)
    index = {(i['sequence'], int(i['frame_idx'])): i for i in ds.pandaset_infos}
    for s in seqs:
        for f in (1, 40, 78):
            info = index[(s, f)]
            p = ds._get_lidar_points(info, ds._get_pose(info))
            coord, inten, _, _ = seg.load(seg.frames.index((s, f)))
            assert p.shape[1] == 4 and len(p) == len(coord), (s, f)
            assert np.array_equal(p[:, 3], inten[:, 0]), (s, f)
            if arm != PITCHED:                     # moved with its boxes in prepare_data: the next test
                assert np.array_equal(p[:, :3] + ds.shift, coord), (s, f)


def _plain_samples(name, edit=None):
    cfg = _cfg(name)
    cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST = []
    if edit:
        edit(cfg)
    return _dataset(cfg), cfg


def _rows(x, places=5):
    return set(map(tuple, np.round(np.asarray(x, dtype=np.float64), places).tolist()))


def test_the_pitched_row_moves_points_and_boxes_as_detections_row():
    """The sample the detector gets (augmentation off): its points are the segmentation row's, its boxes are the ones that
    detection's own pitch row hands its detector, class by class. A loader that moved the points alone fails."""
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    from pcseg.pandaset_seg import PandasetSeg
    ours, cfg = _plain_samples(PITCHED)
    ref, _ = _plain_samples('p1x-64')
    det = EasyDict()
    _in_tools(lambda: cfg_from_yaml_file(
        'cfgs/da-ieee-access-analysis/factorswap-pandaset/centerpoint-factorswap-pandaset-r5-pitch.yaml', det))
    det.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST = []
    theirs = _in_tools(lambda: PandasetDataset(dataset_cfg=det.DATA_CONFIG, class_names=det.CLASS_NAMES, training=True,
                                               root_path=DATA, logger=_Log(), model_ontology=det.get('ONTOLOGY', None)))
    for i in theirs.pandaset_infos:
        for k in ('lidar_path', 'cuboids_path'):
            i[k] = i[k].replace('/root/ST3D/data/pandaset', DATA)
    where = {(i['sequence'], int(i['frame_idx'])): n for n, i in enumerate(theirs.pandaset_infos)}
    seg = PandasetSeg({'ROOT': DATA + '/dataset', 'SEQUENCES': sorted({i['sequence'] for i in ours.pandaset_infos}),
                       'LIDAR_DEVICE': 0, 'SHIFT_COOR': list(cfg.DATA_CONFIG.SHIFT_COOR), 'CLASS_MAP': 'pandaset_scalr17',
                       'GRID_SIZE': 0.05, 'FACTOR_OPS': dict(cfg.DATA_CONFIG.FACTOR_SWAP)}, True)
    moved = boxes = 0
    for i in np.linspace(0, len(ours) - 1, num=12).round().astype(int).tolist():
        f = (ours.pandaset_infos[i]['sequence'], int(ours.pandaset_infos[i]['frame_idx']))
        a, b, t = ours[i], ref[i], theirs[where[f]]
        coord = seg.load(seg.frames.index(f))[0]
        got = a['points'][:, :3]
        assert _rows(got) <= _rows(coord), f       # the sample's points are the ones inside the range
        lo, hi = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE[:3]), np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE[3:])
        assert abs(((coord[:, :2] >= lo[:2]) & (coord[:, :2] <= hi[:2])).all(1).sum() - len(got)) <= 5, f
        assert _rows(a['gt_boxes'], 4) == _rows(t['gt_boxes'], 4), f
        moved += len(_rows(a['gt_boxes'], 4) - _rows(b['gt_boxes'], 4))
        boxes += len(a['gt_boxes'])
    assert boxes > 100 and moved > 0.9 * boxes


def test_a_pitch_of_zero_changes_no_training_sample():
    """bug_prevention_checklist rule 8 for the move in prepare_data: 42 augmented frames against the base. The rotation's
    arithmetic is float64 about the pivot, so the coordinates agree to rounding."""
    ref = _dataset(_cfg('p1x-64'))
    cfg = _cfg(PITCHED)
    cfg.DATA_CONFIG.FACTOR_SWAP = {'DETECTION': {'PITCH_DEG': 0.0, 'PIVOT': [0.0, 0.0, 1.88]}}
    ours = _dataset(cfg)
    for i in np.linspace(0, len(ref) - 1, num=42).round().astype(int).tolist():
        np.random.seed(1000 + i)
        a = ours[i]
        np.random.seed(1000 + i)
        b = ref[i]
        assert a['gt_boxes'].shape == b['gt_boxes'].shape and np.array_equal(a['gt_boxes'][:, 7], b['gt_boxes'][:, 7]), i
        assert np.abs(a['gt_boxes'] - b['gt_boxes']).max(initial=0) < 2e-4, i
        assert abs(len(a['points']) - len(b['points'])) <= 3, i       # a point on the range's edge


def test_the_validation_set_never_sees_a_swap():
    for name in sorted(ARMS):
        cfg = _cfg(name)
        assert cfg.DATA_CONFIG_TAR.get('FACTOR_SWAP', None) is None and not cfg.DATA_CONFIG_TAR.get('FACTOR_SWAP_EVAL', False)
        val = _dataset(cfg, 'DATA_CONFIG_TAR', training=False)
        assert val.factor_ops is None and val.render is None


def test_a_moved_cloud_is_not_scored_against_unmoved_boxes():
    cfg = _cfg(PITCHED)
    cfg.DATA_CONFIG.FACTOR_SWAP_EVAL = True
    with pytest.raises(ValueError, match='did not move'):
        _dataset(cfg, training=False)


def test_a_redraw_is_refused():
    cfg = _cfg('p1x-64-n-pattern')
    cfg.DATA_CONFIG.FACTOR_SWAP.REDRAW = True
    with pytest.raises(ValueError, match='FACTOR_SWAP takes'):
        _dataset(cfg)


def test_nuscenes_intensity_needs_a_network_that_reads_it():
    cfg = _cfg('p1x-64-n-intensity')
    cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list = ['x', 'y', 'z']
    with pytest.raises(ValueError, match='does not read intensity'):
        _dataset(cfg)


def test_the_training_set_is_the_labelled_sequences():
    from pcseg.pandaset_seg import has_semseg
    cfg = _cfg('p1x-gt')
    train, val = _dataset(cfg), _dataset(cfg, 'DATA_CONFIG_TAR', training=False)
    assert len(train) == 45 * 80 and all(has_semseg(DATA + '/dataset', i['sequence']) for i in train.pandaset_infos)
    assert len(val) == 20 * 80                     # evaluation keeps every val frame unless EVAL_ONLY_LABELLED
    cfg.DATA_CONFIG_TAR.EVAL_ONLY_LABELLED = True
    assert len(_dataset(cfg, 'DATA_CONFIG_TAR', training=False)) == 15 * 80


def test_a_render_needs_the_labelled_sequences():
    cfg = _cfg('p1x-gt-b0-identity')
    cfg.DATA_CONFIG.TRAIN_ONLY_LABELLED = False
    with pytest.raises(ValueError, match='TRAIN_ONLY_LABELLED'):
        _dataset(cfg)


def test_unknown_swap_keys_are_refused():
    cfg = _cfg('p1x-64')
    cfg.DATA_CONFIG.FACTOR_SWAP = {'RANGE': {'MAX': 50.0}}
    with pytest.raises(ValueError, match='CONE, DENSITY, INTENSITY, RENDER, RING, DETECTION'):
        _dataset(cfg)


def test_the_identity_cone_changes_no_training_sample():
    """bug_prevention_checklist rule 8: the swap key at its identity setting against the base, >= 40 augmented frames."""
    ref = _dataset(_cfg('p1x-64'))
    cfg = _cfg('p1x-64-a3-cone')
    cfg.DATA_CONFIG.FACTOR_SWAP.CONE.FOV_DEG = 360.0
    ours = _dataset(cfg)
    for i in np.linspace(0, len(ref) - 1, num=42).round().astype(int).tolist():
        np.random.seed(1000 + i)
        a = ours[i]
        np.random.seed(1000 + i)
        b = ref[i]
        for k in ('points', 'voxels', 'voxel_coords', 'voxel_num_points', 'gt_boxes'):
            assert np.array_equal(a[k], b[k]), '%s frame %d' % (k, i)


@pytest.mark.parametrize('arm', ['p1x-64-a3-cone', 'p1x-gt-a1-density', 'p1x-gt-b1-lines', 'p1x-64-n-pattern', 'p1x-64-n-count',
                                 'p1x-64-n-density', 'p1x-64-n-missing'])
def test_a_box_the_swap_empties_leaves_the_training_targets(arm):
    """Target dump (rule 4), augmentation off so the boxes can be matched: the swapped sample's boxes are the reference
    sample's boxes that still hold a point of the swapped cloud."""
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    ref_name = ARMS[arm][0] if arm != 'p1x-gt-b1-lines' else 'p1x-gt'
    cfgs = [_cfg(arm), _cfg(ref_name)]
    for c in cfgs:
        c.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST = []
    ours, ref = _dataset(cfgs[0]), _dataset(cfgs[1])
    lim = float(cfgs[0].DATA_CONFIG.POINT_CLOUD_RANGE[3])
    assert np.allclose(np.abs(cfgs[0].DATA_CONFIG.POINT_CLOUD_RANGE[:2]), lim)
    dropped = kept = 0
    for i in np.linspace(0, len(ref) - 1, num=12).round().astype(int).tolist():
        a, b = ours[i], ref[i]
        key = lambda x: tuple(np.round(np.asarray(x, dtype=np.float64), 4).tolist())
        rows_a, rows_b = {key(x) for x in a['gt_boxes']}, {key(x) for x in b['gt_boxes']}
        if arm != 'p1x-gt-b1-lines':               # a keep mask only removes points, so only removes boxes
            assert rows_a <= rows_b, 'frame %d: a box that the reference lacks' % i
        # The zero-point filter counts the cloud before the range crop; the sample's points are after it. So compare
        # only boxes lying wholly inside the range in x and y, whose points the crop cannot remove.
        inner = lambda c: max(abs(c[0]), abs(c[1])) + 0.5 * np.hypot(c[3], c[4]) < lim
        rows_a, rows_b = {c for c in rows_a if inner(c)}, {c for c in rows_b if inner(c)}
        cand = sorted(rows_a | rows_b)             # a render can also light a box the raw cloud misses
        if not cand:
            continue
        n = points_in_boxes_cpu(a['points'][:, :3], np.array(cand, dtype=np.float32)[:, :7]).sum(1)
        assert rows_a == {c for c, k in zip(cand, n) if k >= 1}, 'frame %d' % i
        dropped += len(rows_b - rows_a)
        kept += len(rows_a)
    assert kept > 0 and (dropped > 0 or arm == 'p1x-gt-b1-lines')
