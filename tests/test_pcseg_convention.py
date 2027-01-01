"""The source's class convention in the target's training labels (pcseg/class_convention.py, DATA.TRAIN_LABEL_SWAP; experiments_md
episodes/20270101_02; bug_prevention_checklist rules 1, 2, 4, 8).

- The swapped tables are those of the report, class by class, and go through nuScenes' official 16 classes.
- Ignored and undeclared raw ids behave as in the target's own table (0 and the other left-out classes stay IGNORE, -1 raises).
- Only the training labels change: the points, their order, the val set and every config without the key stay what they were.
- The length rule moves car points alone, by the boxes of that frame, and agrees with a second implementation.
"""
import copy
import os
import pickle

import numpy as np
import pytest

from test_pcseg_waymo import CLOUDS, LABELS, _Log, _dataset, _load, data
from pcseg import IGNORE, class_convention as cc, pandaset_seg, waymo_seg
from pcseg.class_map import NUSCENES_RAW32_NAMES, build_class_map

PANDA = '/home/koyama/data/pandaset/dataset'
BOXES = LABELS + '/boxes_v1_train.pkl'
P, W = ('pandaset_scalr17', 'pandaset_scalr17_in_nuscenes_convention'), ('waymo_22', 'waymo_22_in_nuscenes_convention')
boxes = pytest.mark.skipif(not os.path.isfile(BOXES), reason='Waymo box files absent')
panda = pytest.mark.skipif(not os.path.isdir(PANDA), reason='PandaSet absent')


def _pair(p):
    _, names, table, absent = cc.SWAPS[p[1]]
    return build_class_map(p[0]), cc.ClassMap(names, table, absent=absent)


# --- the tables ---------------------------------------------------------------------------------------------------------

# PandaSet raw ids (classes.json): 8 to 10 markings, 12 Driveway, 34 Pylons, 35 Road Barriers, 36 Signs, 38 Construction Signs.
@pytest.mark.parametrize('pair, moved', [
    (P, {8: 'road', 9: 'road', 10: 'road', 12: 'road', 34: 'manmade', 35: 'manmade', 36: 'manmade', 38: 'manmade'}),
    (W, {5: 'motorcycle', 6: 'bicycle', 8: 'building', 9: 'building', 10: 'building', 16: 'vegetation', 17: 'walkable', 19: 'road', 20: 'road'})])
def test_the_swap_moves_these_raw_classes_and_no_other(pair, moved):
    own, new = _pair(pair)
    assert own.names == new.names and own.num_classes == new.num_classes and len(own.lut) == len(new.lut)
    got = {r: new.names[new.lut[r]] for r in range(len(own.lut)) if new.lut[r] != own.lut[r]}
    assert got == moved
    assert np.array_equal(own.lut == IGNORE, new.lut == IGNORE) and own.lut[0] == IGNORE                # ignored stays ignored
    points = {own.names[own.lut[r]] for r in moved} - {new.names[c] for c in new.lut if c >= 0}
    assert points == set(cc.SWAPS[pair[1]][3]), 'the classes without a training point'
    for bad in ([-1], [len(own.lut)]):
        with pytest.raises(ValueError, match='outside the declared range'):
            new(np.array(bad))


@pytest.mark.parametrize('table, key', [(cc.PANDASET_TO_NUSCENES, 'pandaset'), (cc.WAYMO_TO_NUSCENES, 'waymo')])
def test_every_trained_raw_class_is_decided_or_listed_as_open(table, key):
    assert {r for r, n in table.items() if n is None} == set(cc.OPEN[key])
    assert {n for n in table.values() if n is not None} <= set(NUSCENES_RAW32_NAMES)


def test_a_table_that_skips_a_class_or_lands_on_an_ignored_one_is_refused():
    own = {0: None, 1: 'a', 2: 'b'}
    words = {'car': 'a', 'truck': 'b'}
    assert cc.in_nuscenes_convention(own, {1: 'vehicle.truck', 2: None}, words) == {0: None, 1: 'b', 2: 'b'}
    for table in ({1: 'vehicle.car'}, {0: 'vehicle.car', 1: None, 2: None}):
        with pytest.raises(ValueError, match='misses raw ids'):
            cc.in_nuscenes_convention(own, table, words)
    with pytest.raises(ValueError, match='leaves static.other out'):
        cc.in_nuscenes_convention(own, {1: 'static.other', 2: None}, words)
    with pytest.raises(AssertionError, match='no raw id maps to'):
        cc.ClassMap(['a', 'b'], {0: 'a'}, absent=())
    with pytest.raises(AssertionError, match='no raw id maps to'):
        cc.ClassMap(['a', 'b'], {0: 'a', 1: 'b'}, absent=('b',))                                     # declared absent, yet present


# --- the configs ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('row, base, pair', [('spunet-swap-p64-convention', 'spunet-pandaset64', P), ('spunet-swap-waymo-convention', 'spunet-waymo-top', W)])
def test_a_row_is_its_reference_with_other_training_labels(monkeypatch, row, base, pair):
    import train_seg

    class Recorder:
        def __init__(self, cfg, training, logger=None):
            n = (798, 202) if 'LABEL_ROOT' in cfg else (45, 15)
            self.cfg, self.sequences = cfg, range(n[0] if training else n[1])
    monkeypatch.setattr(waymo_seg, 'WaymoSeg', Recorder)
    monkeypatch.setattr(pandaset_seg, 'PandasetSeg', Recorder)
    a, b = copy.deepcopy(_load(row)), copy.deepcopy(_load(base))
    ours, ref = train_seg.build_datasets(a), train_seg.build_datasets(b)
    assert ours['val'].cfg == ref['val'].cfg and ours['val'].cfg['CLASS_MAP'] == pair[0]
    assert 'LABEL_SWAP' not in ref['train'].cfg and 'LABEL_SWAP' not in ours['val'].cfg
    swap = ours['train'].cfg.pop('LABEL_SWAP')
    assert ours['train'].cfg == ref['train'].cfg and swap['CLASS_MAP'] == pair[1]
    assert dict(a.DATA.pop('TRAIN_LABEL_SWAP')) == swap
    for x in (a, b):
        x.pop('TAG', None), x.pop('_BASE_CONFIG_', None)
    assert dict(a) == dict(b)
    a.DATA.TRAIN_LABEL_SWAP, a.DATA.FACTOR_SWAP = swap, {'DENSITY': {}}
    with pytest.raises(ValueError, match='one factor at a time'):
        train_seg.build_datasets(a)


def test_the_length_rule_is_the_detection_swaps():
    long = _load('spunet-swap-waymo-convention').DATA.TRAIN_LABEL_SWAP.LONG_CAR_IS_TRUCK
    assert long.MIN_LENGTH == 5.55 and long.BOXES == BOXES


# --- the length rule on made-up boxes -------------------------------------------------------------------------------------

def _rule(tmp_path, rows, names=None, frame=3):
    b = np.asarray(rows, dtype=np.float32)
    rec = [{'point_cloud': {'lidar_sequence': 's', 'sample_idx': frame}, 'annos': {'name': np.array(names or ['Vehicle'] * len(b)), 'gt_boxes_lidar': b}},
           {'point_cloud': {'lidar_sequence': 's', 'sample_idx': 9}, 'annos': {'name': np.array([]), 'gt_boxes_lidar': np.zeros((0, 7), np.float32)}}]
    with open(tmp_path / 'b.pkl', 'wb') as f:
        pickle.dump(rec, f)
    return cc.LongVehicles({'MIN_LENGTH': 5.5, 'BOXES': str(tmp_path / 'b.pkl')})


def test_car_points_in_a_long_box_become_truck_and_nothing_else_moves(tmp_path):
    # A 6 m box along y at (10, 0), a 5.5 m one (the limit belongs to the rule), a 5.4 m one, a 2 m one inside the first.
    r = _rule(tmp_path, [[10, 0, 1, 6, 2, 2, np.pi / 2], [30, 0, 1, 5.5, 2, 2, 0], [50, 0, 1, 5.4, 2, 2, 0], [10, 2, 1, 2, 1, 2, 0]])
    xyz = np.array([[10, 0, 1], [10, -2.9, 1], [12.9, 0, 1], [30, 0, 1], [50, 0, 1], [10, 2, 1], [10, 0, 2.5], [10, 0, 1], [10, 0, 1]], np.float32)
    raw = np.array([1, 1, 1, 1, 1, 1, 1, 18, 2])
    before = raw.copy()
    assert r(xyz, raw, 's', 3).tolist() == [2, 2, 1, 2, 1, 1, 1, 18, 2] and np.array_equal(raw, before)
    assert r(xyz, raw, 's', 9) is raw and r(xyz[:0], raw[:0], 's', 3).tolist() == []
    with pytest.raises(ValueError, match='has no record'):
        r(xyz, raw, 's', 4)


def test_boxes_of_other_classes_do_not_count(tmp_path):
    r = _rule(tmp_path, [[10, 0, 1, 6, 2, 2, 0], [20, 0, 1, 6, 2, 2, 0]], ['Sign', 'Vehicle'])
    assert r(np.array([[10, 0, 1], [20, 0, 1]], np.float32), np.array([1, 1]), 's', 3).tolist() == [1, 2]


@pytest.mark.parametrize('over, training, err', [
    ({'CLASS_MAP': 'pandaset_scalr17_in_nuscenes_convention'}, True, 'swaps pandaset_scalr17'), ({}, False, 'TRAINING set'),
    ({'OTHER': 1}, True, 'unknown keys'), ({'LONG_CAR_IS_TRUCK': {'MIN_LENGTH': 0, 'BOXES': 'x'}}, True, 'MIN_LENGTH > 0')])
def test_the_reader_refuses(tmp_path, over, training, err):
    with pytest.raises(ValueError, match=err):
        _dataset(tmp_path, training, LABEL_SWAP=dict({'CLASS_MAP': W[1]}, **over))


def test_the_swap_needs_a_known_name_no_other_factor_and_waymo_for_lengths(tmp_path):
    with pytest.raises(KeyError, match='unknown label swap'):
        cc.LabelSwap({'CLASS_MAP': 'waymo_22'}, 'waymo_22', True)
    with pytest.raises(ValueError, match='is for Waymo'):
        cc.LabelSwap({'CLASS_MAP': P[1], 'LONG_CAR_IS_TRUCK': {'MIN_LENGTH': 5.55, 'BOXES': BOXES}}, P[0], True)
    with pytest.raises(ValueError, match='one factor at a time'):
        _dataset(tmp_path, True, LIDARS='top', LABEL_SWAP={'CLASS_MAP': W[1]}, FACTOR_OPS={'DENSITY': {}})


def test_the_reader_on_synthetic_files_changes_names_alone(tmp_path):
    (a, _), (b, _) = _dataset(tmp_path, True), _dataset(tmp_path, True, LABEL_SWAP={'CLASS_MAP': W[1]})
    own, new = _pair(W)
    for i in range(len(a)):
        x, y = a.load(i), b.load(i)
        assert all(np.array_equal(p, q) for p, q in zip(x[:2], y[:2])) and x[3] == y[3]
        seen = x[2] >= 0
        assert np.array_equal(seen, y[2] >= 0) and (~seen).any()                                     # side LiDARs and class 0 stay IGNORE
        to = {c: new.lut[r] for r, c in enumerate(own.lut) if c >= 0}
        assert np.array_equal(y[2][seen], [to[c] for c in x[2][seen]])


# --- the real data, >= 40 frames ----------------------------------------------------------------------------------------------

def _sets(row, base):
    import train_seg
    a, b = copy.deepcopy(_load(row)), copy.deepcopy(_load(base))
    for c in (a, b):
        c.DATA.AUG = None
    return train_seg.build_datasets(a, _Log()), train_seg.build_datasets(b, _Log())


def _some(ds, n=42):
    return np.linspace(0, len(ds) - 1, n).round().astype(int).tolist()


@panda
def test_pandaset_rows_differ_in_the_names_of_the_training_labels_alone():
    ours, ref = _sets('spunet-swap-p64-convention', 'spunet-pandaset64')
    own, new = _pair(P)
    moved = set()
    for i in _some(ref['train']):
        x, y = ref['train'].load(i), ours['train'].load(i)
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[3] == y[3]
        seq, frame = ref['train'].frames[i]
        raw = pandaset_seg.read_frame(PANDA, seq, frame, 0, ref['train'].pose(seq, frame))[1]
        assert np.array_equal(own(raw), x[2]) and np.array_equal(new(raw), y[2])
        moved |= set(np.unique(raw[x[2] != y[2]]).tolist())
    assert {8, 10, 12, 36} <= moved <= {8, 9, 10, 12, 34, 35, 36, 38}, moved
    for i in _some(ref['val'], 5):
        assert all(np.array_equal(p, q) for p, q in zip(ref['val'].load(i)[:3], ours['val'].load(i)[:3]))


@data
@boxes
def test_waymo_rows_differ_in_the_names_of_the_training_labels_alone():
    ours, ref = _sets('spunet-swap-waymo-convention', 'spunet-waymo-top')
    own, new = _pair(W)
    with open(BOXES, 'rb') as f:
        rec = {(r['point_cloud']['lidar_sequence'], r['point_cloud']['sample_idx']): r['annos'] for r in pickle.load(f)}
    assert set(ours['train'].frames) == ours['train'].label_swap.long.known == set(rec)
    car, truck = own.names.index('car'), own.names.index('truck')
    n_long = n_car = 0
    for i in _some(ref['train']):
        x, y = ref['train'].load(i), ours['train'].load(i)
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[3] == y[3]
        to = {c: new.lut[r] for r, c in enumerate(own.lut) if c >= 0}
        want = np.array([to.get(c, IGNORE) for c in x[2]])
        # A second implementation of the length rule: the boxes' corners frame by rotation matrices, the smallest box holding each point.
        a = rec[ref['train'].frames[i]]
        p = x[0].astype(np.float64) - ref['train'].shift
        best = np.full(len(p), np.inf)
        size = np.zeros(len(p))
        for name, b in zip(a['name'], np.asarray(a['gt_boxes_lidar'], np.float64)):
            if name != 'Vehicle':
                continue
            R = np.array([[np.cos(b[6]), -np.sin(b[6]), 0], [np.sin(b[6]), np.cos(b[6]), 0], [0, 0, 1]])
            inside = (np.abs((p - b[:3]) @ R) < b[3:6] / 2).all(1)
            smaller = inside & (b[3:6].prod() < best)
            best[smaller], size[smaller] = b[3:6].prod(), b[3]
        long = (x[2] == car) & (size >= 5.55)
        want[long] = truck
        assert np.array_equal(y[2], want), ref['train'].frames[i]
        n_long, n_car = n_long + long.sum(), n_car + (x[2] == car).sum()
    assert .03 < n_long / n_car < .35, 'share of car points that the rule moves: %.3f' % (n_long / n_car)      # 15 % on val (20270101_02 §3.4)
    for i in _some(ref['val'], 5):
        assert all(np.array_equal(p, q) for p, q in zip(ref['val'].load(i)[:3], ours['val'].load(i)[:3]))
