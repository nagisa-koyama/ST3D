"""The factor-swap rows with nuScenes' values (tools/cfgs/pcseg/spunet-swap-*.yaml, pcseg/factor_ops.py DETECTION;
experiments_md episodes/20261230_01; bug_prevention_checklist rules 1, 4, 5, 8).

- A row's block is detection's TRAIN_FACTOR_SWAP block, and the row differs from its base config in that block only.
- Its training points are the points of detection's row, frame by frame, on >= 40 real frames per sensor.
- The labels stay with their points, IGNORE included, and numpy's global RNG is not used.
- Identity settings give the base row's samples on the same frames. The val set never sees the swap.
- A pitched row's boxes are detection's pitched boxes (the joint rows).
- The rows that read intensity (every factor-swap row since 2026-12-30) train on the clouds of the x, y, z rows checked
  above, differ from the 4-channel oracle in the swap only, and give the network each kept point's recorded intensity.
"""
import copy
import functools
import os
import pickle
import sys

import numpy as np
import pytest

from pcseg import IGNORE
from pcseg import factor_ops as fo
from pcseg import pandaset_seg as ps_mod
from pcseg.class_map import build_class_map
from pcseg.pandaset_seg import PandasetSeg, has_semseg, load_poses, read_frame

ROOT = '/home/koyama/data/pandaset/dataset'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, 'tools')
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
SHIFT = np.asarray([0.0, 0.0, 0.30], dtype=np.float32)
A = 'cfgs/da-ieee-access-analysis/'
ROWS = {      # row: (base, device, detection's row)
    'swap-p64-density-xyz': ('pandaset64-xyz', 0, None),                      # rates computed at detection's launch
    'swap-p64-missing-xyz': ('pandaset64-xyz', 0, A + 'factorswap-pandaset/centerpoint-factorswap-pandaset-r11-reflection.yaml'),
    'swap-p64-pitch-xyz': ('pandaset64-xyz', 0, A + 'factorswap-pandaset/centerpoint-factorswap-pandaset-r5-pitch.yaml'),
    'swap-p64-intensity': ('pandaset64', 0, A + 'item72/centerpoint-item72-pandaspin-imap.yaml'),
    'swap-gt-pattern-xyz': ('pandasetgt-xyz', 1, A + 'item73/centerpoint-item73-p-lattice.yaml'),
    'swap-gt-count-xyz': ('pandasetgt-xyz', 1, A + 'item73/centerpoint-item73-l-latcount.yaml'),
    'swap-gt-density-xyz': ('pandasetgt-xyz', 1, A + 'item73/centerpoint-item73-c1-density.yaml'),
    'swap-gt-missing-xyz': ('pandasetgt-xyz', 1, A + 'item73/centerpoint-item73-r11-reflection.yaml'),
    'swap-gt-pitch-xyz': ('pandasetgt-xyz', 1, A + 'item73/centerpoint-item73-r5-pitch.yaml'),
    'swap-gt-intensity': ('pandasetgt', 1, A + 'item73/centerpoint-item73-imap.yaml'),
}
RAW = {       # the row that reads intensity: (its base = the 4-channel oracle, device, the x, y, z row with the same swap)
    **{'swap-%s-%s' % (m, f): (b, d, 'swap-%s-%s-xyz' % (m, f)) for m, b, d, fs in (
        ('p64', 'pandaset64', 0, ('density', 'missing', 'pitch')),
        ('gt', 'pandasetgt', 1, ('pattern', 'count', 'density', 'missing', 'pitch'))) for f in fs},
    'swap-p64-pattern': ('pandaset64', 0, 'p1-n1-nuslat-xyz'), 'swap-p64-count': ('pandaset64', 0, 'p1-n1d-nuslat-density-xyz')}
data = pytest.mark.skipif(not os.path.isdir(ROOT), reason='PandaSet absent')


def _in_tools(fn, *a):
    cwd = os.getcwd()
    os.chdir(TOOLS)
    try:
        return fn(*a)
    finally:
        os.chdir(cwd)


@functools.lru_cache(maxsize=None)
def _row(name):
    import train_seg
    return _in_tools(train_seg.load_cfg, 'cfgs/pcseg/spunet-%s.yaml' % name)


@functools.lru_cache(maxsize=None)
def _det(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cfg = _in_tools(cfg_from_yaml_file, path, EasyDict())
    cfg.DATA_CONFIG.DATA_PATH = os.path.dirname(ROOT)
    return cfg


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x.replace('/storage/', '/home/koyama/data/') if isinstance(x, str) else x


class _Recorder:
    def __init__(self, cfg, training, logger=None):
        self.cfg, self.sequences = cfg, list(cfg['SEQUENCES'])[:45 if training else 15]


@pytest.mark.parametrize('name', sorted(ROWS))
def test_row_is_its_base_plus_detections_block(monkeypatch, name):
    import train_seg
    base, device, det = ROWS[name]
    a, b = copy.deepcopy(_row(name)), copy.deepcopy(_row(base))
    monkeypatch.setattr(ps_mod, 'PandasetSeg', _Recorder)
    sets = train_seg.build_datasets(a)
    assert 'FACTOR_OPS' in sets['train'].cfg and 'FACTOR_OPS' not in sets['val'].cfg and 'EVAL_PERTURB' not in a.DATA
    assert int(a.DATA.LIDAR_DEVICE) == device and a.MODEL.IN_CHANNELS == (4 if name.endswith('intensity') else 3)
    swap = _plain(a.DATA.pop('FACTOR_SWAP'))
    if det is not None:
        assert swap == {'DETECTION': _plain(_det(det).DATA_CONFIG.TRAIN_FACTOR_SWAP)}
        assert int(_det(det).DATA_CONFIG.LIDAR_DEVICE) == device
    else:
        ref = _det('cfgs/da-ieee-access/centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml').DATA_CONFIG
        ring = dict(swap['RING'])
        assert ring.pop('MODE') == 'fov_cut' and ring == _plain(ref.RING_FOV_CUT)
        keep = swap['DETECTION']['RANGE_KEEP']
        assert np.allclose(keep['EDGES'], np.linspace(0, ref.HIST_DIST_MAX_DIST, ref.HIST_DIST_BINS + 1))
        stored = '/home/koyama/data/item133/V/p_C1.json'
        if os.path.isfile(stored):
            import json
            rate = json.load(open(stored))
            assert rate['cfg'].endswith('centerpoint-global-fovcut-recount-pandaset2nuscenes.yaml')
            assert np.abs(np.minimum(rate['rates']['rate'], 1.0) - keep['RATE']).max() < 1e-6
    for x in (a, b):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)


@pytest.mark.parametrize('name', sorted(RAW))
def test_row_with_intensity_is_the_oracle_plus_the_checked_swap(monkeypatch, name):
    import train_seg
    base, device, twin = RAW[name]
    a, b, x = (copy.deepcopy(_row(n)) for n in (name, base, twin))
    assert a.MODEL.IN_CHANNELS == 4 and 'FEATURE_COLUMNS' not in a.MODEL and x.MODEL.IN_CHANNELS == 3
    monkeypatch.setattr(ps_mod, 'PandasetSeg', _Recorder)
    ours, theirs = train_seg.build_datasets(a), train_seg.build_datasets(x)
    assert int(a.DATA.LIDAR_DEVICE) == device and 'FACTOR_OPS' not in ours['val'].cfg and 'EVAL_PERTURB' not in a.DATA
    for k in ('train', 'val'):                                     # the clouds of the x, y, z row, on both splits
        assert _plain(ours[k].cfg) == _plain(theirs[k].cfg)
    assert _plain(ours['train'].cfg['FACTOR_OPS']) == _plain(a.DATA.pop('FACTOR_SWAP')) != {}
    for c in (a, b):
        c.pop('TAG', None), c.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)


def test_every_swap_config_is_checked_here():
    have = {f[len('spunet-'):-len('.yaml')] for f in os.listdir(os.path.join(TOOLS, 'cfgs/pcseg')) if f.startswith('spunet-swap-')
            and not f.startswith('spunet-swap-waymo-')}                       # those: tests/test_pcseg_waymo_swaps.py
    assert have == set(ROWS) | set(RAW) | {'swap-p64-convention'}               # that one: tests/test_pcseg_convention.py


@pytest.mark.parametrize('spec,device', [
    ({'DETECTION': {'GT_DIM_SCALE': {'Car': 1.1}}}, 0), ({'DETECTION': {'LATTICE_THIN': {}}}, 1),
    ({'DETECTION': dict(RANGE_KEEP={'EDGES': [0, 10], 'RATE': [0.5]}, PITCH_DEG=1.0, PIVOT=[0, 0, 0])}, 0),
    ({'DETECTION': {'INTENSITY_MAP': {'TABLES': '/home/koyama/data/intensity_tables/nuscenes2pandagt_rings.npz'}}}, 0),
    ({'DETECTION': {'PITCH_DEG': 1.0, 'PIVOT': [0, 0, 0]}, 'CONE': {'FOV_DEG': 360}}, 1),
    ({'DETECTION': {'RANGE_KEEP': {'EDGES': [0, 10], 'RATE': [0.5]}}, 'CONE': {'FOV_DEG': 360}}, 1)])
def test_box_factors_two_factors_and_the_other_sensors_table_raise(spec, device):
    with pytest.raises((ValueError, AssertionError)):
        fo.FactorOps(spec, device, SHIFT)


def test_pandar64_is_not_thinned_about_pandargts_origin():
    with pytest.raises(ValueError, match='PandarGT'):
        fo.FactorOps(_plain(_row('swap-gt-pattern-xyz').DATA.FACTOR_SWAP), 0, SHIFT)


def test_missing_returns_refuse_an_intensity_that_was_changed_before():
    op = fo.FactorOps(_plain(_row('swap-p64-missing-xyz').DATA.FACTOR_SWAP), 0, SHIFT)
    xyz = np.random.default_rng(0).uniform(-40, 40, (500, 3)).astype(np.float32)
    with pytest.raises(ValueError, match='multiples'):
        op(xyz, np.full(500, 0.5011, dtype=np.float32), '001/00')


# --- real frames --------------------------------------------------------------------------------------------------------

def _frames():
    seqs = [s for s in _row('pandaset64-xyz').DATA.SPLITS.train if has_semseg(ROOT, s)]
    return [(s, f) for s in seqs[:21] for f in (3, 61)]


@functools.lru_cache(maxsize=None)
def _cached(seq, frame, device):
    return read_frame(ROOT, seq, frame, device, load_poses(ROOT, seq)[frame])


@pytest.fixture
def cached_reader(monkeypatch):
    monkeypatch.setattr(ps_mod, 'read_frame',
                        lambda root, seq, frame, device, pose: tuple(a.copy() for a in _cached(seq, frame, device)))


def _set(device, ops, training=True, class_map='pandaset_scalr17'):
    c = {'ROOT': ROOT, 'SEQUENCES': sorted({s for s, _ in _frames()}), 'LIDAR_DEVICE': device, 'SHIFT_COOR': SHIFT.tolist(),
         'CLASS_MAP': class_map, 'GRID_SIZE': 0.05}
    if ops is not None:
        c['FACTOR_OPS'] = ops
    ds = PandasetSeg(c, training=training)
    return ds, [ds.frames.index(f) for f in _frames()]


def _det_set(path):
    import logging
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    cfg = copy.deepcopy(_det(path))
    table = cfg.DATA_CONFIG.get('TRAIN_FACTOR_SWAP', {}).get('INTENSITY_MAP', None)
    if table is not None:
        table.TABLES = _plain(table.TABLES)
    ds = PandasetDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=list(cfg.CLASS_NAMES), training=True,
                         logger=logging.getLogger(__name__), model_ontology=cfg.get('ONTOLOGY', None))
    for i in ds.pandaset_infos:                                                    # baked container paths
        for k in ('lidar_path', 'cuboids_path'):
            i[k] = i[k].replace('/root/ST3D/data/pandaset', os.path.dirname(ROOT))
    return ds


def _det_points(ds, info, key):
    """Detection's points and boxes of one training frame, up to prepare_data (PandasetDataset.__getitem__'s steps)."""
    from pcdet.datasets import loader_factor_swap
    pose = ds._get_pose(info)
    points = ds._get_lidar_points(info, pose)
    points[:, 0:3] += np.array(ds.dataset_cfg.SHIFT_COOR, dtype=np.float32)
    boxes, names, _ = ds._get_annotations(info, pose)
    boxes[:, 0:3] += np.array(ds.dataset_cfg.SHIFT_COOR, dtype=np.float32)
    d = loader_factor_swap.apply({'points': points, 'gt_boxes': boxes, 'gt_names': names}, ds.dataset_cfg.TRAIN_FACTOR_SWAP,
                                 ds.class_names, ds.map_ontology_dataset_to_model, key, 'pandaset')
    return d['points'], d['gt_boxes']


@data
@pytest.mark.parametrize('name', sorted(k for k in ROWS if ROWS[k][2] is not None))
def test_training_points_are_detections(cached_reader, name):
    _, device, det = ROWS[name]
    ours, idxs = _set(device, _plain(_row(name).DATA.FACTOR_SWAP))
    theirs = _det_set(det)
    infos = {(i['sequence'], int(i['frame_idx'])): i for i in theirs.pandaset_infos}
    cm = build_class_map('pandaset_scalr17')
    assert len(idxs) >= 40
    changed = differ = total = ignored = 0
    np.random.seed(3)
    state = np.random.get_state()[1].copy()
    for i in idxs:
        seq, frame = ours.frames[i]
        coord, strength, seg, key = ours.load(i)
        assert np.array_equal(np.random.get_state()[1], state)
        want, _ = _det_points(theirs, infos[(seq, frame)], key)
        pts, raw, _ = _cached(seq, frame, device)
        got = np.concatenate([coord, strength], 1)
        if len(got) == len(want) and np.abs(got - want[:, :4]).max(initial=0) < 2e-5:
            same = len(got)
        else:                         # REFLECTION_DROP: float32 against float64 ego coordinates at a class or range edge
            assert name.split('-')[2] == 'missing', (name, key, len(got), len(want))
            a, b = ({tuple(r) for r in np.round(x[:, :3], 3).tolist()} for x in (got, want))
            same = len(got) - len(a ^ b)
        differ += len(got) - same
        total += len(got)
        idx, _ = ours.factor_ops(pts[:, :3] + SHIFT, pts[:, 3], key)        # the labels stay with their points
        assert np.array_equal(seg, cm(raw)[idx])
        ignored += int((seg == IGNORE).sum())
        changed += len(idx) != len(pts) or np.abs(coord - pts[:, :3] - SHIFT).max() > 0.01 or \
            not np.array_equal(strength[:, 0], pts[:, 3])
        assert np.array_equal(ours.load(i)[0], coord)
    assert differ <= 1e-3 * total and changed == len(idxs) and ignored > 0, (differ, total, changed, ignored)


@data
@pytest.mark.parametrize('name', sorted(RAW))
def test_a_kept_point_keeps_its_recorded_intensity(cached_reader, name):
    """What the 4-channel network reads: column 3 of the training sample is the intensity recorded at that point."""
    ds, idxs = _set(RAW[name][1], _plain(_row(name).DATA.FACTOR_SWAP))
    for i in idxs[::4]:
        pts = _cached(*ds.frames[i], RAW[name][1])[0]
        coord, strength, _, _ = ds.load(i)
        if 'pitch' in name:
            assert np.array_equal(strength[:, 0], pts[:, 3])                          # every point, in the recorded order
            coord = pts[:, :3] + SHIFT
        else:
            assert 0 < len(coord) < len(pts)
        recorded = set(map(tuple, np.concatenate([pts[:, :3] + SHIFT, pts[:, 3:4]], 1).tolist()))
        assert set(map(tuple, np.concatenate([coord, strength], 1).tolist())) <= recorded
        feat = ds[i]['feat']
        assert feat.shape[1] == 4 and feat.dtype == np.float32 and set(feat[:, 3].tolist()) <= set(pts[:, 3].tolist())
        assert len(np.unique(feat[:, 3])) > 10


@data
@pytest.mark.parametrize('name', sorted(ROWS) + ['swap-p64-count', 'swap-p64-pattern'])
def test_rows_reach_the_spawned_loader_workers(name):
    """The training loader's workers are spawned, so the data set is pickled with its operators (45019 died there: a lambda)."""
    import torch
    ds, idxs = _set({**ROWS, **RAW}[name][1], _plain(_row(name).DATA.FACTOR_SWAP))
    again = pickle.loads(pickle.dumps(ds))
    assert again.factor_ops.describe() == ds.factor_ops.describe() and ('DETECTION' in ds.factor_ops.describe()) == (name in ROWS)
    for x, y in zip(ds.load(idxs[0])[:3], again.load(idxs[0])[:3]):
        assert np.array_equal(x, y)
    if name.endswith('gt-pitch-xyz'):                       # one row through real workers; they share nothing with this process
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idxs[:2]), batch_size=None, num_workers=1,
                                         multiprocessing_context='spawn')
        assert len(list(dl)) == 2


@data
def test_density_row_keeps_nuscenes_count(cached_reader):
    """Pandar64's density row: every kept point is on a channel inside nuScenes' view, and the kept share per range bin is
    the block's rate."""
    ops = _plain(_row('swap-p64-density-xyz').DATA.FACTOR_SWAP)
    keep = ops['DETECTION']['RANGE_KEEP']
    cut, idxs = _set(0, {'RING': ops['RING']})
    ours, _ = _set(0, ops)
    n = np.zeros((2, 50))
    for i in idxs:
        a, b = cut.load(i)[0], ours.load(i)[0]
        assert set(map(tuple, b.tolist())) <= set(map(tuple, a.tolist()))
        for k, x in enumerate((a, b)):
            r = np.linalg.norm(x[:, :2].astype(np.float64), axis=1)
            n[k] += np.histogram(np.minimum(r, 74.99), bins=np.asarray(keep['EDGES'], dtype=np.float64))[0]
    big = n[0] * np.asarray(keep['RATE']) > 2000
    assert big.sum() > 30 and np.abs(n[1][big] / n[0][big] / np.asarray(keep['RATE'])[big] - 1).max() < 0.1


@data
def test_identity_settings_give_the_base_samples(cached_reader):
    edges = [0, 10, 1000]
    from pcdet.datasets import intensity_swap
    lat = {**_plain(_row('swap-gt-pattern-xyz').DATA.FACTOR_SWAP)['DETECTION']['LATTICE_THIN']}
    zero = {'ground': [0.0] * 7, 'above': [0.0] * 7}
    for device, blocks in ((0, [{'PITCH_DEG': 0.0, 'PIVOT': [0, 0, 1.88]}, {'RANGE_KEEP': {'EDGES': edges, 'RATE': [1, 1]}},
                               {'REFLECTION_DROP': {'MODE': 'threshold', 'E': zero, 'T': zero, 'Q': zero}}]),
                           (1, [{'LATTICE_THIN': {**lat, 'KEEP_ALL': True}}, {'LATTICE_COUNT': {**lat, 'EDGES': edges, 'FULL': True}},
                                {'REFLECTION_DROP': {'MODE': 'threshold', 'E': zero, 'T': zero, 'Q': zero}}])):
        base, idxs = _set(device, None)
        for block in blocks:
            ds, _ = _set(device, {'DETECTION': block})
            for i in idxs:
                for x, y in zip(base.load(i)[:3], ds.load(i)[:3]):
                    assert x.dtype == y.dtype and x.shape == y.shape, (block, base.frames[i])
                    assert np.abs(x.astype(np.float64) - y).max() <= (1e-5 if 'PITCH_DEG' in block else 0)
    path = '/home/koyama/data/intensity_tables/nuscenes2pandaspin_rings.npz'
    ds, idxs = _set(0, {'DETECTION': {'INTENSITY_MAP': {'TABLES': path}}})
    real = intensity_swap.load_tables(path)
    intensity_swap._TABLES[path] = intensity_swap.identity_tables(real['edges'])
    try:
        base, _ = _set(0, None)
        assert all(np.abs(base.load(i)[1] - ds.load(i)[1]).max() < 1e-6 for i in idxs[:10])
    finally:
        intensity_swap._TABLES[path] = real


@data
@pytest.mark.parametrize('name', ['swap-p64-pitch-xyz', 'swap-gt-pitch-xyz', 'swap-gt-density-xyz'])
def test_joint_rows_boxes_are_detections(cached_reader, name):
    """PandasetSegBoxes under a swap: the boxes and their zero-point filter are those of detection's row."""
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    import torch
    from pcseg.multitask.seg_boxes import PandasetSegBoxes
    _, device, det = ROWS[name]
    theirs = _det_set(det)
    infos = {(i['sequence'], int(i['frame_idx'])): i for i in theirs.pandaset_infos}
    cfg = dict(_set(device, _plain(_row(name).DATA.FACTOR_SWAP))[0].cfg)
    ds = PandasetSegBoxes(cfg, True, theirs)
    n = 0
    for f in _frames()[::3]:
        i = ds.frames.index(f)
        ds.load(i)
        got = ds.frame_boxes(i, ds._coord)
        points, boxes = _det_points(theirs, infos[f], '%s/%02d' % f)
        names = [theirs.map_ontology_dataset_to_model[x] for x in theirs._get_annotations(infos[f], theirs._get_pose(infos[f]))[1]]
        if 'pitch' in name:                   # the oracle's count: before the pitch
            points, ref = _cached(f[0], f[1], device)[0].copy(), theirs._get_annotations(infos[f], theirs._get_pose(infos[f]))[0]
            points[:, :3] += SHIFT
            ref[:, :3] += SHIFT
        else:
            ref = boxes
        inside = points_in_boxes_cpu(torch.from_numpy(points[:, :3]), torch.from_numpy(ref[:, :7])).numpy().sum(1)
        keep = np.array([x in theirs.class_names for x in names]) & (inside >= 1)
        assert got.shape == (keep.sum(), 8) and np.abs(got[:, :7] - boxes[keep][:, :7]).max(initial=0) < 1e-5
        n += len(got)
    assert n > 100
