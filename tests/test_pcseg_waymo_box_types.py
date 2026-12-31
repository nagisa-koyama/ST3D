"""Waymo's Vehicle boxes split by its point labels, for W->N and nothing else (pcseg/waymo_box_types.py; experiments_md
episodes/20270101_01). The first half holds the limit the user set on 2027-01-01: every way in which the split boxes could reach
N->W, or another row with Waymo as the target, must stop with BoxTypesOutsidePair. The second half checks the types and the targets. CPU only."""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'tools' / 'analysis', ROOT / 'tools', ROOT):
    sys.path.insert(0, str(p))

import pcseg_waymo_box_types as build  # noqa: E402
from pcseg import waymo_box_types as wt  # noqa: E402

CLOUDS, LABELS = build.ROOT, build.LABELS
data = pytest.mark.skipif(not os.path.isfile(LABELS + '/boxes_v1_train.pkl'), reason='Waymo box files absent')
HEAD = ['car', 'truck', 'bus', 'motorcycle', 'pedestrian', 'bicycle']
Outside = wt.BoxTypesOutsidePair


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


def _cfg(name):
    import train_seg
    return _in_tools(lambda: train_seg.load_cfg('cfgs/pcseg/%s.yaml' % name))


def _det(file=None, pair='W->N'):
    """The detection block of the multi-task rows; with `file`, a head in nuScenes' vocabulary and the typed boxes."""
    import train_mtl_spunet as m
    d = _in_tools(lambda: m.load_detection(m.DETECTION))
    for row in [d.ROW] + list(d.BOX_ROWS.values()):
        for k in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
            if row[k].DATASET == 'WaymoDataset':
                row[k].DATA_PATH = os.path.dirname(CLOUDS)
        if file is not None:
            row.CLASS_NAMES, row.ONTOLOGY = list(HEAD), 'nuscenes'
            row.MODEL.DENSE_HEAD.CLASS_NAMES_EACH_HEAD = [list(HEAD)]
    if file is not None:
        from easydict import EasyDict
        d.BOX_TYPES = EasyDict(FILE=str(file), PAIR=pair)
    return d


def _file(path, segments, **header):
    d = {'header': dict({'version': wt.VERSION, 'pair': wt.PAIR, 'source': wt.SOURCE, 'split': wt.SPLIT, 'types': wt.TYPES,
                         'min_points': wt.MIN_POINTS}, **header), 'segments': segments}
    with open(path, 'wb') as f:
        pickle.dump(d, f)
    return str(path)


# --- W->N only ----------------------------------------------------------------------------------------------------------

GOOD = dict(pair='W->N', source='WaymoSeg', split='train', training=True)


def test_the_pair_itself_passes():
    wt.check_pair(**GOOD)
    wt.check_pair(scored=['NuScenesSeg'], **GOOD)


@pytest.mark.parametrize('over', [
    {'pair': 'N->W'}, {'pair': None}, {'pair': ''}, {'pair': 'w->n'}, {'pair': 'W->P_r'}, {'pair': 'P_s->W'},
    {'source': 'NuScenesSeg'}, {'source': 'PandasetSeg'}, {'split': 'val'}, {'split': None}, {'training': False},
    {'scored': ['WaymoSeg']}, {'scored': ['NuScenesSeg', 'WaymoSeg']}, {'scored': ['PandasetSeg']}, {'swap': {'POINT_DROP': {}}}])
def test_every_other_use_is_an_assertion(over):
    with pytest.raises(AssertionError, match='W->N only') as e:
        wt.check_pair(**dict(GOOD, **over))
    assert e.type is Outside


def test_the_assertions_survive_python_O():
    code = ("from pcseg import waymo_box_types as w\n"
            "try:\n    w.check_pair('N->W', 'NuScenesSeg', 'train', True)\n"
            "except w.BoxTypesOutsidePair:\n    print('stopped')")
    out = subprocess.run([sys.executable, '-O', '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == 'stopped', out.stderr[-500:]


def test_the_file_is_made_from_the_train_split_only():
    index = {'train': {'a': [0], 'b': [0]}, 'val': {'c': [0]}}
    assert wt.make_header('train', ['a', 'b'], index)['pair'] == 'W->N'
    for split, segments in (('val', ['c']), ('train', ['a', 'c']), ('train', ['unknown'])):
        with pytest.raises(Outside):
            wt.make_header(split, segments, index)
    with pytest.raises(Outside):                                             # a segment listed in both splits
        wt.make_header('train', ['a'], dict(index, val={'a': [0]}))


def test_the_builder_has_no_way_to_another_split(tmp_path, monkeypatch):
    """No option names a split, and an index whose train split holds a val segment stops before any label is read."""
    with pytest.raises(SystemExit):
        build.main(['--split', 'val', '--out', str(tmp_path)])
    (tmp_path / 'index_v1.json').write_text(json.dumps({'version': 1, 'splits': {'train': {'x': [0]}, 'val': {'x': [0]}}}))
    monkeypatch.setattr(build.waymo_seg, 'read_labels', lambda *a: pytest.fail('a label was read'))
    with pytest.raises(Outside):
        build.main(['--labels', str(tmp_path), '--out', str(tmp_path / 'out')])
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('header', [{'pair': 'N->W'}, {'split': 'val'}, {'source': 'NuScenesSeg'}])
def test_a_file_of_another_pair_or_split_is_refused(tmp_path, header):
    good, bad = _file(tmp_path / 'a.pkl', {}), _file(tmp_path / 'b.pkl', {}, **header)
    wt.BoxTypes(good, *GOOD.values())
    with pytest.raises(Outside):
        wt.BoxTypes(bad, *GOOD.values())


def test_n2w_training_config_stops_before_its_data_are_read(tmp_path, monkeypatch):
    """N->W trains on nuScenes; its analysis rows on Waymo's clouds with a factor swap. Neither may switch the types on."""
    import train_mtl_spunet as m
    import train_seg
    monkeypatch.setattr(train_seg, 'build_datasets', lambda *a, **k: pytest.fail('the data set was built'))
    f = _file(tmp_path / 'a.pkl', {})
    for name in ('spunet-nuscenes', 'spunet-nuscenes-mtl', 'spunet-swap-waymo-density', 'spunet-pandaset64-xyz'):
        with pytest.raises(Outside):
            m.build_datasets(_det(f), 'det', _cfg(name))
    with pytest.raises(Outside):
        m.build_datasets(_det(f, pair='N->W'), 'det', _cfg('spunet-waymo'))


def test_a_model_trained_on_them_is_scored_on_nuscenes_only(tmp_path):
    """Checked when the row starts (make_parts), again when it scores, and Waymo's own val split is left out."""
    import train_mtl_spunet as m
    w, n, own = 'cfgs/pcseg/spunet-waymo.yaml', 'cfgs/pcseg/spunet-nuscenes-mtl.yaml', _cfg('spunet-waymo')
    typed, plain = _det(_file(tmp_path / 'a.pkl', {})), _det()
    args = lambda *s: m.parse_args(['--task', 'det'] + [x for p in s for x in ('--score', p)])[0]
    _in_tools(lambda: m.make_parts(args(n), typed))
    for scored in ((w,), (n, w), ('cfgs/pcseg/target-waymo-as-nuscenes.yaml',), ('cfgs/pcseg/spunet-pandaset64-xyz.yaml',)):
        with pytest.raises(Outside):
            _in_tools(lambda: m.make_parts(args(*scored), typed))
        with pytest.raises(Outside):
            _in_tools(lambda: m.score_cfgs(typed, own, scored))
        _in_tools(lambda: m.make_parts(args(*scored), plain))                 # a row without the key is as before
    assert [c.DATA.NAME for c in _in_tools(lambda: m.score_cfgs(typed, own, [n])).values()] == ['NuScenesSeg']
    assert [c.DATA.NAME for c in _in_tools(lambda: m.score_cfgs(plain, own, [n])).values()] == ['WaymoSeg', 'NuScenesSeg']
    for name in ('spunet-waymo', 'target-waymo-as-nuscenes'):
        with pytest.raises(Outside):
            _in_tools(lambda: m.with_boxes(typed, 'WaymoSeg', dict(_cfg(name).DATA, SPLIT='val'), False))


@pytest.fixture
def cpu_cuda(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)


def test_its_checkpoint_loads_into_no_other_row(tmp_path, cpu_cuda):
    """N->W's model, or any model whose config lacks the key, refuses the weights, and the other way round. Same head on both sides, so
    nothing but the mark tells them apart."""
    import train_mtl_spunet as m
    from pcseg.engine import load_checkpoint
    typed, plain = _det(_file(tmp_path / 'a.pkl', {})), _det(tmp_path / 'a.pkl')
    del plain['BOX_TYPES']
    w2n, n2w = _cfg('spunet-waymo'), _cfg('spunet-nuscenes')
    a, b = m.build_model(typed, 'det', w2n, 22), m.build_model(plain, 'det', n2w, 22)
    assert set(a.state_dict()) - set(b.state_dict()) == {wt.MARK} and not set(b.state_dict()) - set(a.state_dict())
    for name, model in (('typed', a), ('plain', b)):
        torch.save({'epoch': 3, 'model_state': model.state_dict()}, tmp_path / (name + '.pth'))
    assert load_checkpoint(tmp_path / 'typed.pth', a) == load_checkpoint(tmp_path / 'plain.pth', b) == 3
    before = {k: v.clone() for k, v in b.state_dict().items()}
    with pytest.raises(Outside, match='trained on'):
        load_checkpoint(tmp_path / 'typed.pth', b)
    assert all(torch.equal(v, before[k]) for k, v in b.state_dict().items())
    with pytest.raises(Outside, match='trained without'):
        load_checkpoint(tmp_path / 'plain.pth', a)
    with pytest.raises(Outside):
        m.build_model(typed, 'det', n2w, 22)


# --- the rule -----------------------------------------------------------------------------------------------------------

def test_points_are_counted_in_the_turned_box_by_class():
    box = np.array([[10.0, 5.0, 1.0, 4.0, 2.0, 2.0, np.pi / 6], [40.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0]])
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    along = lambda u, v, z: [10 + u * c - v * s, 5 + u * s + v * c, z]
    pts = np.array([along(1.9, .9, 1), along(-1.9, -.9, 1.9), along(1.9, 1.1, 1), along(2.1, 0, 1), along(0, 0, 2.1), along(0, 0, .1), along(0, .5, 1)])
    raw = np.array([1, 13, 1, 1, 1, 5, 22])                                  # car, motorcycle, ..., motorcyclist, sidewalk
    inside, by = wt.frame_counts(pts, raw, box)
    assert inside.tolist() == [4, 0] and by.tolist() == [[1, 1, 0, 0, 0, 2], [0] * 6]


@pytest.mark.parametrize('raw', [[-1], [23], [255]])
def test_a_label_outside_the_enum_raises(raw):
    """bug_prevention_checklist rules 1 and 2: -1 would read the last entry of the table."""
    with pytest.raises(ValueError, match='point labels'):
        wt.frame_counts(np.zeros((1, 3)), np.array(raw), np.zeros((1, 7)))


def test_every_point_class_has_its_type_or_none():
    proto = {1: 'car', 2: 'truck', 3: 'bus', 4: 'other_vehicle', 5: 'motorcycle', 13: 'motorcycle'}
    for raw in range(23):
        _, by = wt.frame_counts(np.zeros((9, 3)), np.full(9, raw), np.array([[0, 0, 0, 1, 1, 1, 0.0]]))
        code, share, n = wt.object_type([9], by)
        assert (wt.TYPES[code - 1] if code else None) == proto.get(raw) and (share, n) == ((1.0, 1) if raw in proto else (0.0, 0))


def test_the_vote():
    by = lambda **k: [k.get('none', 0)] + [k.get(t, 0) for t in wt.TYPES]
    one = lambda *frames: wt.object_type([sum(f) for f in frames], frames)
    assert one() == (wt.UNTYPED, 0.0, 0) and one(by(car=4)) == (wt.UNTYPED, 0.0, 0) and one(by(none=90)) == (wt.UNTYPED, 0.0, 0)
    assert one(by(none=4, truck=1)) == (2, 1.0, 1)                            # five points inside, one of a vehicle class
    code, share, n = one(by(car=9), by(car=6), by(truck=90))                  # more frames win over more points
    assert (wt.TYPES[code - 1], n) == ('car', 3) and share == pytest.approx(15 / 105)
    assert one(by(car=9), by(truck=20))[0] == 2                               # one frame each: the points decide
    assert one(by(car=9), by(truck=9)) == (wt.UNTYPED, 0.0, 2) and one(by(car=5, bus=5)) == (wt.UNTYPED, 0.0, 1)


def test_what_is_not_settled_is_ignored_and_not_guessed(tmp_path):
    names = np.array(['Vehicle', 'Pedestrian', 'Vehicle', 'Vehicle', 'Cyclist', 'Vehicle', 'Sign'])
    code = np.array([2, 255, 0, 4, 255, 5, 255], dtype=np.uint8)
    t = wt.BoxTypes(_file(tmp_path / 'a.pkl', {'s': {'frames': {7: {'type': code}}}}), *GOOD.values())
    assert t.of('s', 7, names).tolist() == ['truck', '', None, None, '', 'motorcycle', '']
    with pytest.raises(ValueError, match='no types'):
        t.of('other', 7, names)
    for wrong in (names[:-1], names[::-1]):
        with pytest.raises(ValueError, match='do not fit'):
            t.of('s', 7, wrong)
    for classes, ontology in ((['Car', 'Pedestrian', 'Cyclist'], 'kitti'), (HEAD, 'kitti'), (['car', 'pedestrian'], 'nuscenes')):
        with pytest.raises(ValueError, match='vocabulary of nuScenes'):
            t.check_classes(classes, ontology)


# --- real frames of the source's train split ----------------------------------------------------------------------------

@pytest.fixture(scope='module')
def real(tmp_path_factory):
    """Six train segments: their file, and the training set of W->N with and without the types."""
    import train_mtl_spunet as m
    out = tmp_path_factory.mktemp('types')
    build.main(['--segments', '6', '--workers', '4', '--out', str(out)])
    f = out / 'w2n_train_smoke6.pkl'
    c = _cfg('spunet-waymo')
    c.TARGET_DUMP_FRAMES = 2
    cfg = {k: v for k, v in _in_tools(lambda: __import__('train_seg')._pair_data(c.DATA))[1].items()}
    cfg.update(SEGMENTS=sorted(wt.read(f)['segments']), AUG=dict(c.DATA.AUG))
    typed, plain = _det(f), _det(f)
    del plain['BOX_TYPES']
    for row in plain.BOX_ROWS.values():
        row.CLASS_NAMES = ['car', 'pedestrian', 'bicycle']
    sets = [_in_tools(lambda: m.with_boxes(d, 'WaymoSeg', dict(cfg), True, _Log())) for d in (typed, plain)]
    return (f,) + tuple(sets)


@data
def test_types_are_those_of_a_second_count(real):
    """The labelled frames of every object, counted again by pcdet's points_in_boxes and voted on by plain Python."""
    from collections import Counter, defaultdict
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from pcseg import waymo_seg
    d = wt.read(real[0])
    label = {1: 'car', 2: 'truck', 3: 'bus', 4: 'other_vehicle', 5: 'motorcycle', 13: 'motorcycle'}
    agree = n = 0
    for seg in list(d['segments'])[:2]:
        with open(os.path.join(CLOUDS, seg, seg + '.pkl'), 'rb') as f:
            infos = {i['point_cloud']['sample_idx']: i['annos'] for i in pickle.load(f)}
        votes, points = defaultdict(Counter), defaultdict(Counter)
        index = waymo_seg.load_index(LABELS + '/index_v1.json', 'train')[seg]
        for k in index:
            a = infos[k]
            v = [j for j, x in enumerate(a['name']) if x == 'Vehicle']
            p, rows = waymo_seg.read_points(CLOUDS, LABELS, seg, k, 'top')
            raw = waymo_seg.read_labels(LABELS, seg, k)[rows]
            m = points_in_boxes_cpu(torch.from_numpy(p[:, :3].astype(np.float32)), torch.from_numpy(a['gt_boxes_lidar'][v].astype(np.float32))).numpy() > 0
            for j, inside in zip(v, m):
                c = Counter(label[x] for x in raw[inside].tolist() if x in label)
                if inside.sum() >= 5 and c:
                    votes[a['obj_ids'][j]][c.most_common(1)[0][0]] += 1
                    points[a['obj_ids'][j]] += c
        for o, (code, *_) in d['segments'][seg]['objects'].items():
            want = votes[o].most_common(1)[0][0] if votes[o] else None
            agree += (wt.TYPES[code - 1] if code else None) == want
            n += 1
    print(agree, n)
    assert n > 60 and agree / n > 0.98                                       # boxes' faces: < here, <= there


@data
def test_only_the_class_of_vehicle_boxes_changes(real):
    """bug_prevention_checklist rule 8, 42 augmented frames against the same row without the key: points, labels, boxes and their order
    are equal; Pedestrian and Cyclist keep their class; a Vehicle box has its type or is ignored; none is dropped."""
    _, typed, plain = real
    assert typed.frames == plain.frames and typed.boxes.class_names == HEAD
    seen = {}
    for i in np.linspace(0, len(plain) - 1, 42).round().astype(int).tolist():
        np.random.seed(i)
        a = typed[i]
        np.random.seed(i)
        b = plain[i]
        assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in b if k != 'gt_boxes'), i
        x, y = a['gt_boxes'], b['gt_boxes']
        assert np.array_equal(x[:, :7], y[:, :7]), i
        for p, q in zip(x[:, 7].astype(int), y[:, 7].astype(int)):
            new = HEAD[p - 1] if p > 0 else p
            seen[(plain.boxes.class_names[q - 1], new)] = seen.get((plain.boxes.class_names[q - 1], new), 0) + 1
            assert q > 0 and (new in ('car', 'truck', 'bus', 'motorcycle', -99) if q == 1 else new == plain.boxes.class_names[q - 1])
    print(seen)
    assert seen[('car', 'car')] > 300 and seen[('car', -99)] > 5 and sum(v for (q, n), v in seen.items() if n in ('truck', 'bus')) > 0


@data
def test_head_targets_of_typed_and_ignored_boxes(real, cpu_cuda):
    """What CenterHead makes of them (rule 4: the TARGETS): a peak in the channel of its type and nowhere else, no peak for an ignored
    box, and a zero loss weight on its centre unless a real object's peak lies there."""
    import train_mtl_spunet as m
    from pcseg.multitask.seg_boxes import collate_boxes
    f, typed, _ = real
    head = m.build_model(_det(f), 'det', _cfg('spunet-waymo'), 22).det.head
    np.random.seed(0)
    batch = collate_boxes([typed[int(i)] for i in np.linspace(0, len(typed) - 1, 8)])
    gt = batch['gt_boxes']
    t = head.assign_targets(gt.clone(), feature_map_size=torch.Size([376, 376]))
    ignored = peaks_n = 0
    for b in range(len(gt)):
        cell = ((gt[b][:, :2] + 75.2) / 0.4).floor().clamp(0, 375).int()
        assert int(t['masks'][0][b].sum()) == int((gt[b, :, 7] > 0).sum())
        for c in range(len(HEAD)):
            peaks = (t['heatmaps'][0][b, c] == 1).nonzero().flip(1).tolist()
            assert {tuple(x) for x in cell[gt[b, :, 7] == c + 1].tolist()} == {tuple(x) for x in peaks}, (b, HEAD[c])
            peaks_n += len(peaks)
        for x, y in cell[gt[b, :, 7] < 0].tolist():
            assert t['heatmap_masks'][0][b, y, x] == 0 or (t['heatmaps'][0][b, :, y, x] == 1).any()
            ignored += 1
    print(peaks_n, ignored)
    assert peaks_n > 50 and ignored > 0


@data
def test_the_dump_and_the_workers(real):
    from pcseg.multitask.spunet_det import boxes_dump
    _, typed, _ = real
    rows = boxes_dump(typed, n_frames=16)
    ok, n = (sum(r['car'].get(k, 0) for r in rows) for k in ('matching', 'labelled_voxels'))
    assert n > 500 and ok / n > 0.8 and sum(r.get('ignored', 0) for r in rows) > 0, (ok, n)
    again = pickle.loads(pickle.dumps(typed))
    np.random.seed(1)
    a = typed[5]
    np.random.seed(1)
    b = again[5]
    assert all(np.array_equal(a[k], b[k]) for k in a)
