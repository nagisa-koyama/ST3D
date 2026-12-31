"""Waymo's point labels (experiments_md episodes/20261231_03): the class maps, the label files cut from the raw tfrecords, the
reader (pcseg/waymo_seg.py) against ST3D's own reader over >= 40 frames, its unlabelled points, the front cone, and the boxes of the
joint reader. The extraction is tested on a tfrecord written here, byte for byte in the protobuf wire format. CPU only."""
import copy
import json
import os
import pickle
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'tools' / 'analysis', ROOT / 'tools', ROOT):
    sys.path.insert(0, str(p))

import pcseg_waymo_labels as extract  # noqa: E402
from pcseg import IGNORE, waymo_seg  # noqa: E402
from pcseg.class_map import build_class_map  # noqa: E402

CLOUDS = '/home/koyama/data/waymo_open_dataset_v_1_4_0/pcdet_structure/waymo_processed_data'
LABELS = '/home/koyama/data/pcseg/waymo_labels'
data = pytest.mark.skipif(not os.path.isfile(LABELS + '/index_v1.json'), reason='Waymo point labels absent')
boxes = pytest.mark.skipif(not os.path.isfile(LABELS + '/boxes_v1_val.pkl'), reason='Waymo box files absent')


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


def _load(name):
    import train_seg
    return _in_tools(lambda: train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name))


# --- class maps ---------------------------------------------------------------------------------------------------------

# waymo-open-dataset protos/segmentation.proto, Segmentation.Type 0..22 (TYPE_ dropped).
PROTO = ('UNDEFINED CAR TRUCK BUS OTHER_VEHICLE MOTORCYCLIST BICYCLIST PEDESTRIAN SIGN TRAFFIC_LIGHT POLE CONSTRUCTION_CONE BICYCLE '
         'MOTORCYCLE BUILDING VEGETATION TREE_TRUNK CURB ROAD LANE_MARKER OTHER_GROUND WALKABLE SIDEWALK').split()
# MuDDoS (arXiv 2511.17455v1) Table 9: shared class -> (nuScenes classes, Waymo classes).
MUDDOS9 = {'car': (['car'], ['CAR']), 'bicycle': (['bicycle'], ['BICYCLE', 'BICYCLIST']),
           'motorcycle': (['motorcycle'], ['MOTORCYCLE', 'MOTORCYCLIST']), 'truck': (['truck'], ['TRUCK']), 'bus': (['bus'], ['BUS']),
           'pedestrian': (['pedestrian'], ['PEDESTRIAN']), 'driveable_surface': (['driveable_surface'], ['ROAD', 'LANE_MARKER']),
           'sidewalk': (['sidewalk'], ['SIDEWALK']), 'terrain': (['terrain'], ['WALKABLE']),
           'vegetation': (['vegetation'], ['VEGETATION', 'TREE_TRUNK'])}


def test_waymo_maps_follow_the_proto_and_the_published_table():
    from pcseg.class_map import NUSCENES_LIDARSEG16_NAMES
    from pcseg_waymo_seg_census import CLASS_NAMES
    raw = build_class_map('waymo_raw23')
    assert [n.upper() for n in raw.names] == PROTO == CLASS_NAMES and raw(np.arange(23)).tolist() == list(range(23))
    own = build_class_map('waymo_22')
    assert own.names == raw.names[1:] and own(np.arange(23)).tolist() == [IGNORE] + list(range(22))
    shared, nus = build_class_map('waymo_nuw10'), build_class_map('nuscenes_nuw10')
    assert shared.names == nus.names == list(MUDDOS9)
    for r, c in enumerate(shared(np.arange(23))):
        want = [k for k, (_, w) in MUDDOS9.items() if PROTO[r] in w]
        assert ([shared.names[c]] if c != IGNORE else []) == want, PROTO[r]
    for c16, c in zip(build_class_map('nuscenes_lidarseg16')(np.arange(32)), nus(np.arange(32))):
        name = None if c16 == IGNORE else NUSCENES_LIDARSEG16_NAMES[c16]
        assert ([nus.names[c]] if c != IGNORE else []) == [k for k, (n, _) in MUDDOS9.items() if name in n]


@pytest.mark.parametrize('name, top', [('waymo_raw23', 23), ('waymo_22', 23), ('waymo_nuw10', 23), ('semantickitti_19', 260),
                                       ('semantickitti_raw34', 260), ('kitti360_18', 45), ('kitti360_raw45', 45)])
def test_the_new_maps_raise_on_sentinels_and_undeclared_ids(name, top):
    cm = build_class_map(name)
    for bad in (-1, -99, top):
        with pytest.raises(ValueError):
            cm(np.array([0, bad]))


# semantic-kitti-api config/semantic-kitti.yaml: learning_map and the names of learning_map_inv's classes.
SK_LEARNING_MAP = {0: 0, 1: 0, 10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4, 20: 5, 30: 6, 31: 7, 32: 8, 40: 9, 44: 10, 48: 11, 49: 12,
                   50: 13, 51: 14, 52: 0, 60: 9, 70: 15, 71: 16, 72: 17, 80: 18, 81: 19, 99: 0, 252: 1, 253: 7, 254: 6, 255: 8,
                   256: 5, 257: 5, 258: 4, 259: 5}
SK_19 = ('car bicycle motorcycle truck other-vehicle person bicyclist motorcyclist road parking sidewalk other-ground building '
         'fence vegetation trunk terrain pole traffic-sign').split()


def test_semantickitti_19_is_the_official_learning_map():
    from pcseg.class_map import SEMANTICKITTI_LABELS
    cm = build_class_map('semantickitti_19')
    ids = np.array(sorted(SK_LEARNING_MAP))
    assert cm.names == SK_19 and cm(ids).tolist() == [SK_LEARNING_MAP[i] - 1 for i in ids]        # 0 (ignored) -> IGNORE = -1
    raw = build_class_map('semantickitti_raw34')
    assert sorted(SEMANTICKITTI_LABELS) == ids.tolist() == list(SEMANTICKITTI_LABELS)
    assert raw(ids).tolist() == list(range(34)) and raw.names[25] == 'other-object'


def test_the_development_split_of_semantickitti_leaves_the_published_val_alone():
    from pcseg.semantickitti_seg import SPLITS, SPLITS_DEV
    assert sorted(SPLITS_DEV['train'] + SPLITS_DEV['val']) == SPLITS['train'] and SPLITS['val'] == ['08']
    c = _load('target-semantickitti-dev-as-nuscenes')
    assert {k: list(v) for k, v in c.DATA.SPLITS.items()} == SPLITS_DEV


# --- extraction ---------------------------------------------------------------------------------------------------------

def _vi(v):
    v &= (1 << 64) - 1                                                       # negatives: ten bytes, two's complement
    out = b''
    while True:
        out += bytes([(v & 0x7f) | (0x80 if v > 0x7f else 0)])
        v >>= 7
        if not v:
            return out


def _msg(fn, payload):
    return _vi(fn << 3 | 2) + _vi(len(payload)) + payload


def _matrix(a):
    a = np.asarray(a)
    vals = a.astype('<f4').tobytes() if a.dtype.kind == 'f' else b''.join(_vi(int(v)) for v in a.reshape(-1))
    return _msg(1, vals) + _msg(2, _msg(1, b''.join(_vi(d) for d in a.shape)))


def _laser(name, ri, seg=None):
    r1 = _msg(2, zlib.compress(_matrix(ri))) + (_msg(6, zlib.compress(_matrix(seg))) if seg is not None else b'')
    return _msg(5, _vi(1 << 3) + _vi(name) + _msg(2, r1) + _msg(3, _msg(2, zlib.compress(_matrix(ri * 0)))))


def _record(path, frames):
    with open(path, 'wb') as f:
        for lasers in frames:
            b = _msg(1, b'\x0a\x03abc') + b''.join(lasers)
            f.write(struct.pack('<Q', len(b)) + b'\0' * 4 + b + b'\0' * 4)


def _images(seed, h=4, w=10):
    """A TOP range image with empty pixels, its labels (instance -1 on classes without instances) and the stored cloud."""
    rng = np.random.default_rng(seed)
    ri = rng.uniform(1, 50, (h, w, 4)).astype(np.float32)
    ri[..., 0][rng.random((h, w)) < 0.3] = -1
    ri[..., 3] = np.where(rng.random((h, w)) < 0.2, 1, -1)
    sem = rng.integers(0, 23, (h, w)) * (ri[..., 0] > 0)
    inst = np.where(np.isin(sem, (1, 7)), rng.integers(1, 1200, (h, w)), np.where(sem > 0, -1, 0))
    v = ri[..., 0] > 0
    cloud = np.concatenate([rng.normal(0, 20, (v.sum(), 3)), ri[v][:, 1:]], 1)
    side = np.concatenate([rng.normal(0, 5, (7, 5)), np.full((7, 1), -1)], 1)
    return ri, np.stack([inst, sem], -1), np.concatenate([cloud, side]).astype(np.float32)


def _segment(tmp_path, name='segment-1_2_with_camera_labels'):
    raw, clouds, out = tmp_path / 'individual_files' / 'training', tmp_path / 'clouds', tmp_path / 'labels'
    for d in (raw, clouds / name):
        os.makedirs(d, exist_ok=True)
    (tmp_path / 'labels').mkdir(exist_ok=True)
    truth, frames, infos = {}, [], []
    for k in range(4):
        ri, seg, cloud = _images(k)
        labelled = k in (1, 3)
        frames.append([_laser(2, ri[:2]), _laser(1, ri, seg if labelled else None)])
        infos.append({'point_cloud': {'sample_idx': k}, 'num_points_of_each_lidar': [len(cloud) - 7, 7]})
        np.save(clouds / name / ('%04d.npy' % k), cloud)
        if labelled:
            v = ri[..., 0] > 0
            truth[k] = seg[v][:, 1], np.maximum(seg[v][:, 0], 0), cloud
    _record(raw / (name + '.tfrecord'), frames)
    with open(clouds / name / (name + '.pkl'), 'wb') as f:
        pickle.dump(infos, f)
    return str(raw / (name + '.tfrecord')), str(clouds), str(out), name, truth


def test_labels_are_cut_in_the_order_of_the_stored_cloud(tmp_path):
    path, clouds, out, name, truth = _segment(tmp_path)
    r = extract.do_segment((path, clouds, out))
    assert r['error'] is None and r['frames'] == [1, 3] == list(truth) and r['split'] == 'train'
    for k, (sem, inst, cloud) in truth.items():
        with np.load(os.path.join(out, name, '%04d.npz' % k)) as z:
            assert np.array_equal(z['sem'], sem) and np.array_equal(z['inst'], inst) and z['n'].tolist() == [len(sem), len(cloud)]
    assert sum(map(sum, r['classes'])) == sum(len(t[0]) for t in truth.values())


@pytest.mark.parametrize('what, match', [('order', 'differ'), ('count', 'valid TOP pixels'), ('instance', 'outside the enum'),
                                         ('class', 'outside the enum')])
def test_a_label_image_that_does_not_fit_the_cloud_is_refused(what, match):
    ri, seg, cloud = _images(5)
    n = int((ri[..., 0] > 0).sum())
    assert len(extract.frame_labels(seg, ri, cloud, n)[0]) == n
    v = np.argwhere(ri[..., 0] > 0)[0]
    if what == 'order':
        cloud[[0, 1]] = cloud[[1, 0]]
    elif what == 'count':
        ri[tuple(v)][0] = -1
    else:
        seg[v[0], v[1], 0 if what == 'instance' else 1] = -2 if what == 'instance' else 23
    with pytest.raises(ValueError, match=match):
        extract.frame_labels(seg, ri, cloud, n)


# --- the reader on synthetic files --------------------------------------------------------------------------------------

def _dataset(tmp_path, training=False, **over):
    path, clouds, out, name, truth = _segment(tmp_path)
    extract.do_segment((path, clouds, out))
    json.dump({'version': 1, 'splits': {'train': {name: [1, 3]}, 'val': {}}}, open(out + '/index_v1.json', 'w'))
    cfg = dict(ROOT=clouds, LABEL_ROOT=out, INDEX=out + '/index_v1.json', SPLIT='train', LIDARS='all', CLASS_MAP='waymo_22',
               SHIFT_COOR=[0.0, 0.0, 0.5], GRID_SIZE=0.05)
    cfg.update(over)
    return waymo_seg.WaymoSeg(cfg, training), truth


def test_reader_gives_side_lidars_no_label_and_drops_no_label_zones(tmp_path):
    ds, truth = _dataset(tmp_path)
    assert len(ds) == 2 and ds.unlabelled_points and [ds.load(i)[3] for i in (0, 1)] == ['waymo/1_2/0001', 'waymo/1_2/0003']
    for i, k in enumerate(truth):
        sem, _, cloud = truth[k]
        coord, strength, label, _ = ds.load(i)
        keep = cloud[:, 5] == -1
        want = np.concatenate([sem - 1, np.full(7, IGNORE)])[keep]              # raw 0 (undefined) -> IGNORE as well
        assert (cloud[:len(sem), 5] == 1).any() and (sem == 0).any()
        assert np.array_equal(label, want) and (label[-7:] == IGNORE).all()
        assert np.allclose(coord, cloud[keep, :3] + [0, 0, 0.5]) and np.array_equal(strength[:, 0], np.tanh(cloud[keep, 3]))
    top, _ = _dataset(tmp_path, LIDARS='top')
    assert not top.unlabelled_points
    for i in (0, 1):
        assert np.array_equal(top.load(i)[2], ds.load(i)[2][:-7]) and np.array_equal(top.load(i)[0], ds.load(i)[0][:-7])
    s = ds[0]
    assert len(s['inverse']) == len(s['origin_segment']) and s['segment'].min() >= IGNORE


def test_reader_cuts_the_front_cone_about_the_sensor(tmp_path):
    full, _ = _dataset(tmp_path)
    cut, _ = _dataset(tmp_path, FRONT_CONE={'FOV_DEG': 60.0})
    for i in (0, 1):
        (a, _, la, _), (b, _, lb, _) = full.load(i), cut.load(i)
        d = a[:, :2] - np.array([1.43, 0.0])
        m = (np.abs(np.degrees(np.arctan2(d[:, 1], d[:, 0]))) < 30)
        assert 0 < m.sum() < len(a) and np.array_equal(b, a[m]) and np.array_equal(lb, la[m])


@pytest.mark.parametrize('over, err', [({'LIDARS': 'side'}, ValueError), ({'FACTOR_OPS': {'CONE': {}}}, NotImplementedError),
                                       ({'FRAME_STEP': -1}, ValueError)])
def test_reader_refuses(tmp_path, over, err):
    with pytest.raises(err):
        _dataset(tmp_path, **over)


def test_reader_refuses_another_cloud_or_index(tmp_path):
    ds, _ = _dataset(tmp_path)
    p = os.path.join(ds.root, ds.frames[0][0], '0001.npy')
    np.save(p, np.load(p)[:-1])
    with pytest.raises(ValueError, match='were made for a cloud'):
        ds.load(0)
    json.dump({'version': 2, 'splits': {}}, open(ds.cfg['INDEX'], 'w'))
    with pytest.raises(ValueError, match='index version'):
        waymo_seg.WaymoSeg(ds.cfg, False)


# --- scoring with unlabelled points and ids that are not contiguous -----------------------------------------------------

def test_cross_scoring_leaves_unlabelled_points_out_only_when_told():
    from pcseg.cross_score import evaluate_cross
    raw = torch.tensor([0, 2, IGNORE, 1, IGNORE])
    batch = dict(frame_key=['a', 'b'], origin_segment=raw, origin_offset=torch.tensor([3, 5]), inverse=torch.arange(5),
                 grid_coord=torch.zeros(5, 3), feat=torch.zeros(5, 4), offset=torch.tensor([3, 5]), segment=raw)

    class Net(torch.nn.Module):
        def forward(self, b):
            return torch.nn.functional.one_hot(torch.tensor([1, 0, 1, 1, 0]), 2).float()
    keys, t = evaluate_cross(Net(), [batch], 3, 2, torch.device('cpu'), unlabelled=True)
    assert keys == ['a', 'b'] and t.tolist() == [[[0, 1], [0, 0], [1, 0]], [[0, 0], [0, 1], [0, 0]]]
    with pytest.raises(ValueError, match='raw label outside'):
        evaluate_cross(Net(), [batch], 3, 2, torch.device('cpu'))


def test_merge_takes_the_raw_ids_of_semantickitti():
    from pcseg.class_map import SEMANTICKITTI_LABELS
    from pcseg.cross_score import merge
    cm = build_class_map('semantickitti_19')
    pred = ['car', 'road']
    table = np.zeros((34, 2), int)
    rows = list(SEMANTICKITTI_LABELS)
    table[rows.index(252), 0], table[rows.index(60), 0], table[rows.index(99), 1] = 5, 3, 7   # moving-car, lane-marking, ignored
    m = merge(table, cm, pred, {'car': 'car', 'road': 'road'}, raw_ids=rows)
    assert m[cm.names.index('car'), cm.names.index('car')] == 5 and m[cm.names.index('road'), cm.names.index('car')] == 3
    assert m.sum() == 8
    with pytest.raises(ValueError):
        merge(table, cm, pred, {'car': 'car', 'road': 'road'})


def test_every_reader_has_a_raw_map_for_scoring():
    import score_cross
    assert set(score_cross.RAW_MAPS) == {'NuScenesSeg', 'PandasetSeg', 'WaymoSeg', 'SemanticKittiSeg', 'Kitti360Seg'}
    for name in score_cross.RAW_MAPS.values():
        build_class_map(name)


# --- configs ------------------------------------------------------------------------------------------------------------

def test_waymo_config_is_the_nuscenes_recipe():
    w, n = _load('spunet-waymo'), _load('spunet-nuscenes')
    assert w.MODEL == n.MODEL and w.DATA.AUG == n.DATA.AUG and w.DATA.GRID_SIZE == n.DATA.GRID_SIZE
    a, b = dict(w.OPTIMIZATION), dict(n.OPTIMIZATION)
    assert {k for k in b if a[k] != b[k]} == {'NUM_EPOCHS', 'SAVE_EVERY'} and set(a) == set(b)
    steps = 23691 // 12
    assert min(range(40, 80), key=lambda e: abs(e * steps - 117200)) == w.OPTIMIZATION.NUM_EPOCHS


def test_target_heights_are_rule_g():
    """g: nuScenes -1.815 and Waymo -0.021 (experiments_md 20261007_01 §7.1), SemanticKITTI from its stored measurement."""
    src = _load('spunet-nuscenes-mtl').DATA
    assert src.AXES == 'x_forward' and _load('spunet-waymo').DATA.SHIFT_COOR == [0.0, 0.0, 0.0]
    assert _load('target-waymo-as-nuscenes').DATA.SHIFT_COOR == [0.0, 0.0, round(-1.815 + src.SHIFT_COOR[2] + 0.021, 3)]
    assert _load('target-nuscenes-as-waymo').DATA.SHIFT_COOR == [0.0, 0.0, round(-0.021 + 1.815, 3)]
    p64 = _load('spunet-pandaset64').DATA.SHIFT_COOR
    assert _load('target-waymo-as-pandaset64').DATA.SHIFT_COOR == [0.0, 0.0, round(-0.307 + p64[2] + 0.021, 3)]
    path = '/home/koyama/data/pcseg/pair_data/ground_height_semantickitti.json'
    if os.path.isfile(path):
        h = json.load(open(path))
        assert h['S_src'] == src.SHIFT_COOR[2] and abs(h['g_src'] + h['S_src'] - h['g_tgt'] - h['rule_G']) < 1e-9
        assert _load('target-semantickitti-dev-as-nuscenes').DATA.SHIFT_COOR == [0.0, 0.0, round(h['rule_G'], 3)]


# --- real data ----------------------------------------------------------------------------------------------------------

def _real(split, **over):
    d = _load('spunet-waymo').DATA
    cfg = {k: d[k] for k in ('ROOT', 'LABEL_ROOT', 'INDEX', 'LIDARS', 'SHIFT_COOR', 'CLASS_MAP', 'GRID_SIZE')}
    return waymo_seg.WaymoSeg(dict(cfg, SPLIT=split, **over), False)


@data
def test_the_cloud_is_the_detection_rows_over_44_frames():
    """Bit for bit WaymoDataset.get_lidar, and the labels cover the TOP LiDAR's points alone."""
    from easydict import EasyDict
    from pcdet.datasets.waymo.waymo_dataset import WaymoDataset
    ref = WaymoDataset.__new__(WaymoDataset)
    ref.data_path, ref.dataset_cfg = Path(CLOUDS), EasyDict()
    share = []
    for split, n in (('train', 23691), ('val', 5976)):
        ds = _real(split)
        assert len(ds) == n
        for i in np.linspace(0, n - 1, 22).astype(int):
            seg, f = ds.frames[i]
            want = ref.get_lidar(seg, f)
            coord, strength, label, _ = ds.load(i)
            assert np.array_equal(coord, want[:, :3]) and np.array_equal(strength[:, 0], want[:, 3])
            info = {x['point_cloud']['sample_idx']: x for x in pickle.load(open('%s/%s/%s.pkl' % (CLOUDS, seg, seg), 'rb'))}[f]
            counts = info['num_points_of_each_lidar']
            _, rows = waymo_seg.read_points(CLOUDS, LABELS, seg, f, 'all')
            assert len(waymo_seg.read_labels(LABELS, seg, f)) == counts[0] and (label[rows >= counts[0]] == IGNORE).all()
            share.append((label != IGNORE).mean())
    assert 0.8 < np.mean(share) < 0.95, np.mean(share)


@data
def test_ground_and_cars_lie_where_their_labels_say():
    """Labels and geometry are joined by row order only, so a wrong order would show here: road points lie on the ground plane
    z = 0 and cars' points above it."""
    ds, names = _real('val'), build_class_map('waymo_22').names
    road, car = [], []
    for i in np.linspace(0, len(ds) - 1, 24).astype(int):
        coord, _, label, _ = ds.load(i)
        near = np.linalg.norm(coord[:, :2], axis=1) < 15
        z = coord[:, 2]
        road.append(np.percentile(z[near & (label == names.index('road'))], [5, 50, 95]))
        if (near & (label == names.index('car'))).sum() > 100:
            car.append(np.median(z[near & (label == names.index('car'))]))
    road = np.median(road, axis=0)
    assert abs(road[1]) < 0.1 and road[2] - road[0] < 0.6 and 0.5 < np.median(car) < 1.3, (road, np.median(car))


@data
def test_the_top_lidar_sits_where_the_front_cone_expects_it():
    c = pickle.load(open('/home/koyama/data/waymo_top_calib/top_calib.pkl', 'rb'))
    t = np.array([np.asarray(v['extrinsic']).reshape(4, 4)[:3, 3] for v in c.values()])
    assert len(t) == 1000 and np.abs(t - np.array(waymo_seg.TOP_XYZ)).max() < 1e-6


@data
def test_the_training_script_builds_waymo_and_its_statistics_set():
    import train_seg
    c = _load('spunet-waymo')
    index = waymo_seg.load_index(c.DATA.INDEX, 'train'), waymo_seg.load_index(c.DATA.INDEX, 'val')
    c.DATA.SEGMENTS = {'train': sorted(index[0])[:2], 'val': sorted(index[1])[:1]}
    c.DATA.EXPECT_SEQUENCES, c.DATA.FRAME_STEP = {'train': 2, 'val': 1}, {'train': 3}
    sets = train_seg.build_datasets(c, _Log())
    assert sets['train'].aug is not None and sets['val'].aug is None and sets['train'].training
    assert sets['train'].frames == [(s, f) for s in c.DATA.SEGMENTS['train'] for f in index[0][s][::3]]
    stats = train_seg.build_stats_dataset(c)
    assert stats.frames == sets['train'].frames and not stats.training
    s = sets['train'][0]
    assert s['feat'].shape[1] == 4 and set(np.unique(s['segment'])) <= set(range(-1, 22))
    c.DATA.FACTOR_SWAP = {'CONE': {}}
    with pytest.raises(ValueError, match='no factor operators'):
        train_seg.build_datasets(c)


def test_the_statistics_set_of_semantickitti_reads_the_adaptation_sequences():
    import train_seg
    c = _load('target-semantickitti-dev-as-nuscenes')
    if not os.path.isdir(c.DATA.ROOT):
        pytest.skip('SemanticKITTI absent')
    stats, sets = train_seg.build_stats_dataset(c), train_seg.build_datasets(c)
    assert stats.sequences == ['00', '02', '03', '04', '05', '06', '10'] and not stats.training
    assert sets['val'].sequences == ['01', '07', '09'] and len(sets['val']) == 3793 and len(stats) == 19130 - 3793


# --- points and boxes together ------------------------------------------------------------------------------------------

_CACHE = {}


def _det():
    import train_mtl_spunet as m
    d = _in_tools(lambda: m.load_detection(m.DETECTION))
    for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        if d.BOX_ROWS.WaymoSeg[k].DATASET == 'WaymoDataset':
            d.BOX_ROWS.WaymoSeg[k].DATA_PATH = os.path.dirname(CLOUDS)
    return d


def _joint(split):
    if split not in _CACHE:
        import train_mtl_spunet as m
        c = _load('spunet-waymo')
        if split == 'val':
            _CACHE[split] = _in_tools(lambda: m.scoring_set(_det(), c))
        else:
            c.TARGET_DUMP_FRAMES = 1
            _CACHE[split] = _in_tools(lambda: m.build_datasets(_det(), 'joint', c))['train']
            _CACHE['ref'] = _in_tools(lambda: __import__('train_seg').build_datasets(c))['train']
    return _CACHE[split]


def _some(ds, n=42):
    return np.linspace(0, len(ds) - 1, num=n).round().astype(int).tolist()


@boxes
def test_joint_sample_is_the_segmentation_rows():
    ours = _joint('train')
    ref = _CACHE['ref']
    assert ours.frames == ref.frames and len(ref) == 23691
    for i in _some(ref):
        np.random.seed(i)
        a = ours[i]
        np.random.seed(i)
        b = ref[i]
        assert set(a) - set(b) == {'bev_cell0', 'bev_shift', 'gt_boxes'}
        assert all(np.array_equal(a[k], b[k]) for k in b), i


@boxes
def test_joint_boxes_are_those_of_detections_rows():
    """42 frames without augmentation against WaymoDataset's own training samples. Detection filters empty boxes by Waymo's
    stored count (all returns); the reader counts the points of the cloud, so the comparison counts them for both."""
    from pcdet.datasets.waymo.waymo_dataset import WaymoDataset
    ours, row = _joint('train'), _det().BOX_ROWS.WaymoSeg
    d = copy.deepcopy(row.DATA_CONFIG)
    d.DATA_AUGMENTOR.DISABLE_AUG_LIST = [a.NAME for a in d.DATA_AUGMENTOR.AUG_CONFIG_LIST]

    class Same(WaymoDataset):
        def include_waymo_data(self, mode):
            self.infos = [dict(i, annos={k: v for k, v in i['annos'].items() if k != 'num_points_in_gt'}) for i in ours.boxes.infos]
            self._compensate, self._compensate_classes, self._sweep_infos, self._frame_index = False, None, [], {}
    ref = _in_tools(lambda: Same(dataset_cfg=d, class_names=list(row.CLASS_NAMES), training=True, logger=_Log(),
                                 model_ontology=row.ONTOLOGY))
    aug, ours.aug = ours.aug, None
    seen = np.zeros(4, int)
    try:
        for i in _some(ours):
            s = ours[i]
            got = s['gt_boxes'].copy()
            got[:, :3] += s['bev_shift']
            want = ref[i]['gt_boxes']
            assert ref.infos[i]['frame_id'] == '%s_%03d' % ours.frames[i]
            assert got.shape == want.shape, (i, got.shape, want.shape)
            diff = got - want
            diff[:, 6] -= 2 * np.pi * np.round(diff[:, 6] / (2 * np.pi))
            assert np.abs(diff).max(initial=0) < 2e-5, i
            seen += np.bincount(want[:, 7].astype(int), minlength=4)
    finally:
        ours.aug = aug
    assert seen[0] == 0 and seen[1] > 500 and seen[2] > 100 and seen[3] > 5, seen


@boxes
def test_points_lie_in_the_boxes_of_their_class():
    from pcseg.multitask.spunet_det import boxes_dump
    rows = boxes_dump(_joint('train'), n_frames=24)
    for c, least in (('Car', 2000), ('Pedestrian', 100)):
        ok, n = (sum(r[c].get(k, 0) for r in rows) for k in ('matching', 'labelled_voxels'))
        print(c, ok, n)
        assert n > least and ok / n > 0.8, (c, ok, n)


@boxes
def test_a_perfect_prediction_reaches_the_metric_as_the_annotation():
    from pcseg.multitask.spunet_det import box_annos
    ds = _joint('val')
    keys = ds.keys()
    assert len(ds) == len(ds.boxes.infos) == len(set(keys)) == 5976
    for i in _some(ds, 40):
        annos = ds.boxes.infos[i]['annos']
        car = annos['name'] == 'Vehicle'
        p = annos['gt_boxes_lidar'][car].astype(np.float32) + np.r_[ds.shift, np.zeros(4)].astype(np.float32)
        out = box_annos(ds, [keys[i]], [{'pred_boxes': torch.from_numpy(p), 'pred_scores': torch.ones(len(p)),
                                         'pred_labels': torch.ones(len(p), dtype=torch.long)}])[0]
        assert out['frame_id'] == keys[i] and len(out['name']) == car.sum() and set(out['name']) <= {'Car'}
        assert np.abs(out['boxes_lidar'] - annos['gt_boxes_lidar'][car]).max(initial=0) < 1e-3, i


@boxes
def test_the_metric_on_perfect_predictions(monkeypatch):
    """The official evaluator (its IoU kernel on CPU) on two segments: every annotation as a prediction scores 100 AP."""
    import train_mtl_spunet as m
    from tools.analysis import kitti_eval_cpu
    from pcdet.datasets.kitti import kitti_object_eval_python as package
    from pcseg.multitask.spunet_det import box_annos, box_metrics
    official = kitti_eval_cpu.load_official_eval()
    monkeypatch.setitem(sys.modules, package.__name__ + '.eval', official)
    monkeypatch.setattr(package, 'eval', official, raising=False)
    c = _load('spunet-waymo')
    segs = {s: sorted(waymo_seg.load_index(c.DATA.INDEX, s))[:n] for s, n in (('train', 1), ('val', 2))}
    c.DATA.SEGMENTS, c.DATA.EXPECT_SEQUENCES = segs, {'train': 1, 'val': 2}
    ds = _in_tools(lambda: m.scoring_set(_det(), c))
    assert 0 < len(ds) == len(ds.boxes.infos) < 100
    label, annos = {'Vehicle': 1, 'Pedestrian': 2, 'Cyclist': 3}, []
    for key, info in zip(ds.keys(), ds.boxes.infos):
        a = info['annos']
        k = np.isin(a['name'], list(label))
        p = torch.from_numpy(a['gt_boxes_lidar'][k].astype(np.float32))
        annos += box_annos(ds, [key], [{'pred_boxes': p, 'pred_scores': torch.linspace(0.9, 0.5, len(p)),
                                        'pred_labels': torch.tensor([label[n] for n in a['name'][k]], dtype=torch.long)}])
    ap = box_metrics(ds.boxes, annos, (60.0, 0.0))['all'][1]
    got = [float(ap[k]) for k in ('Car_3d/easy_R40', 'Car_bev/easy_R40', 'Pedestrian_3d/easy_R40')]
    print(got)
    assert min(got) > 99


@boxes
def test_joint_dataset_reaches_spawned_workers():
    ours = _joint('train')
    s = pickle.dumps(ours)
    print('%.0f MB per worker' % (len(s) / 1e6))
    assert len(s) < 400e6
    again = pickle.loads(s)
    np.random.seed(1)
    a = ours[77]
    np.random.seed(1)
    b = again[77]
    assert all(np.array_equal(a[k], b[k]) for k in a)


@boxes
def test_the_front_cut_source_keeps_only_boxes_with_points_in_front():
    """W->P_f trains on Waymo's front 60 degrees: a box whose points are cut away is no training target."""
    import train_mtl_spunet as m
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    base, kept = _joint('train').cfg, {}
    base = {k: v for k, v in base.items() if k != 'AUG'}
    for cone in (None, {'FOV_DEG': 60.0}):
        ds = _in_tools(lambda: m.with_boxes(_det(), 'WaymoSeg', dict(base, FRONT_CONE=cone, FRAME_STEP=7), True, _Log()))
        n = 0
        for i in _some(ds, 12):
            coord = ds.load(i)[0]
            b = ds.frame_boxes(i, coord)
            n += len(b)
            if len(b):
                inside = points_in_boxes_cpu(torch.from_numpy(np.ascontiguousarray(coord)), torch.from_numpy(b[:, :7])).numpy()
                assert (inside.sum(1) > 0).all(), i
            assert cone is None or np.degrees(np.abs(np.arctan2(coord[:, 1], coord[:, 0] - 1.43))).max() < 30.01
        kept[cone is not None] = n
    assert 0 < kept[True] < 0.7 * kept[False], kept


@boxes
@pytest.mark.parametrize('key, value, training, match', [
    ('LIDARS', 'top', False, 'five LiDARs'), ('FRONT_CONE', {'FOV_DEG': 60.0}, False, 'knows no cone'),
    ('SHIFT_COOR', [0.0, 0.0, 1.0], False, 'SHIFT_COOR')])
def test_joint_reader_refuses(key, value, training, match):
    import train_mtl_spunet as m
    c = _load('spunet-waymo')
    c.DATA[key] = value
    with pytest.raises(ValueError, match=match):
        _in_tools(lambda: m.scoring_set(_det(), c))
