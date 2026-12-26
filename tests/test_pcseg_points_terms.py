"""The per-bin pieces of tools/analysis/pcseg_points_terms.py (experiments_md episodes/20261219_03): the bins, which
predictions a bin keeps, the per-object recall, and the declared readings. CPU only."""
import json
import os
import sys

import numpy as np
import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_points_terms as T  # noqa: E402


def test_bins_are_half_open_and_the_last_is_open():
    assert T.bin_of([0, 1, 9, 10, 39, 40, 159, 160, 10 ** 6], T.BINS).tolist() == [-1, 0, 0, 1, 1, 2, 2, 3, 3]
    assert T.bin_of([0, 19.99, 20, 74.9], T.RANGES).tolist() == [0, 0, 1, 2]
    assert T.bin_of([], T.BINS).tolist() == []


def test_a_prediction_stays_by_its_own_count_or_by_matching_an_in_bin_object():
    own = np.array([True, False, False, False])
    iou = np.array([[0.0], [0.69], [0.70], [0.9]])
    assert T.keep_predictions(own, iou, 0.7).tolist() == [True, False, True, True]
    # no in-bin object of the class in the frame: only the own count decides
    assert T.keep_predictions(own, np.zeros((4, 0)), 0.7).tolist() == own.tolist()
    assert T.keep_predictions(np.zeros(0, bool), np.zeros((0, 3)), 0.5).tolist() == []


def test_object_recall_counts_only_the_points_labelled_the_class():
    labels = np.array([1, 1, 1, 2, 1, -1])            # -1 ignored, 2 another class
    preds = np.array([1, 0, 1, 1, 1, 1])
    inside = np.array([[1, 1, 1, 1, 0, 1],            # three labelled 1, two of them predicted 1
                       [0, 0, 0, 0, 1, 0],            # one labelled 1, predicted 1
                       [0, 0, 0, 1, 0, 1]], bool)     # no point labelled 1: left out of the mean
    lab, hit = T.object_points(inside, labels, preds, 1)
    assert lab.tolist() == [3, 1, 0] and hit.tolist() == [2, 1, 0]
    value, n = T.mean_recall(lab, hit)
    assert n == 2 and abs(value - 100 * (2 / 3 + 1) / 2) < 1e-9
    assert T.mean_recall([0, 0], [0, 0]) == (None, 0)


def test_readable_needs_the_bar_and_for_seeds_one_sign():
    assert T.readable([2.0]) == (2.0, True)
    assert T.readable([-1.99])[1] is False
    assert T.readable([3.0, 2.5, 1.0])[1] is True                     # mean 2.17, all positive
    assert T.readable([5.0, 2.0, -0.5])[1] is False                   # mean 2.17, one sign differs
    assert T.readable([3.0, None, 3.0]) == (None, False)              # a missing seed reads nothing


def test_class_difference_follows_the_declared_table():
    # bins: (pedestrian terms, car terms, both classes with enough objects)
    assert T.class_difference([([5.0], [1.0], False)], ([5.0], [1.0]))[0] == 'cannot be read'
    same = [([4.0], [3.5], True), ([1.0], [0.5], True)]
    assert T.class_difference(same, ([6.0], [1.0]))[0] == 'the class difference is explained by the points per object'
    assert T.class_difference(same, ([1.5], [1.0]))[0] == 'no class difference is shown'
    more = [([6.0], [1.0], True), ([1.0], [0.5], True)]
    assert T.class_difference(more, ([6.0], [1.0]))[0].startswith('pedestrians lose more')
    less = [([1.0], [4.0], True)]
    assert T.class_difference(less, ([1.0], [4.0]))[0] == 'cars lose more at the same points'
    both = [([6.0], [1.0], True), ([1.0], [4.0], True)]
    assert T.class_difference(both, ([3.0], [1.0]))[0] == 'the direction differs between bins'
    # three seeds: a bin difference of 2 or more whose signs disagree is not read either way
    seeds = [([5.0, 4.0, 0.0], [1.0, 1.0, 1.0], True)]
    assert T.class_difference(seeds, ([5.0, 5.0, 5.0], [1.0, 1.0, 1.0]))[0].startswith('unclear')
    small = [([1.5, 2.0, 1.0], [1.0, 0.5, 1.5], True)]
    assert T.class_difference(small, ([5.0, 5.0, 5.0], [1.0, 1.0, 1.0]))[0] == \
        'the class difference is explained by the points per object'
    assert T.class_difference(same, ([1.0], [6.0]))[0].startswith('the class difference (cars lose more)')


def test_sparse_minus_dense_uses_the_first_and_last_read_bins():
    bins = [([6.0], False), ([5.0], True), ([2.0], True), ([0.0], True)]
    assert T.sparse_dense(bins) == ('concentrated in sparse objects', 5.0)
    assert T.sparse_dense([([1.0], True), ([4.0], True)])[0] == 'concentrated in dense objects'
    assert T.sparse_dense([([1.0], True), ([2.0], True)])[0] == 'no change with the points is shown'
    assert T.sparse_dense([([1.0], True), ([9.0], False)])[0].startswith('not read')


def test_a_detection_row_is_read_where_its_run_stored_the_evaluation(tmp_path):
    """41273 looked for eval/epoch_115/val/result.pkl; the rows store eval/epoch_115/result.pkl."""
    import pcseg_xtask_read as X
    files = tmp_path / 'files'
    (files / 'eval' / 'epoch_115').mkdir(parents=True)
    (files / 'eval' / 'epoch_115' / 'result.pkl').write_bytes(b'')
    (files / ('%s.yaml' % X.ROWS['a3'][0])).write_text('')
    (files / 'train_summary.json').write_text(json.dumps({'epochs': [{}] * 115}))
    assert T.det_result('a3', str(files)) == str(files / 'eval' / 'epoch_115' / 'result.pkl')
    with pytest.raises(RuntimeError):
        T.det_result('a4', str(files))                    # another row's config: refused


# --- the same-density control b0d (20261226_02 §3) ------------------------------------------------------------------

def s3_file(tmp_path, b0d_seeds=T.SEEDS):
    root, inputs = '/home/koyama/data/pcseg/test_seg/', {}
    for s in T.SEEDS:
        base = 'p1_cross_391' + ('' if s == 's666' else '_' + s)
        for m in ('gt', '64'):
            for v in ('gt', '64'):
                inputs['%s%s/model_%s_on_pandaset%s' % (root, base, m, v)] = (m, v)
        for r in ('a1', 'a2', 'b0', 'b1', 'a3', 'a4') + (('b0d',) if s in b0d_seeds else ()):
            for v in ('gt', '64'):                      # b0d is scored on both sensors; only its own is read here
                inputs['%ss3_%s_%s/spunet-pandaset%s' % (root, r, s, v)] = (r, v)
    d = {'inputs': {k: {'ckpt': '%s_%s.pth' % x, 'cfg_file': 'cfgs/pcseg/spunet-pandaset%s.yaml' % x[1]}
                    for k, x in inputs.items()}}
    f = tmp_path / ('s3_%d.json' % len(b0d_seeds))
    f.write_text(json.dumps(d))
    return str(f)


def test_the_two_same_density_terms_split_b1s_term():
    assert T.pairs() == {t: (t, r) for t, r in T.TERMS.items()}
    p = T.pairs(True)
    assert p['b0-b0d'] == ('b0d', 'b0') and p['b0d-b1'] == ('b1', 'b0d') and p['b1'] == ('b1', 'b0')
    assert 'b0d' not in T.seg_rows() and T.seg_rows(True)['b0d'] == T.DEVICE['b1'] == 1
    assert 'b0d' not in T.DEVICE                                      # detection has no such row
    T.parts_add_up({'b0-b0d': [1.0, None], 'b0d-b1': [2.0, None], 'b1': [3.0, None]})
    for bad in ({'b0-b0d': [1.0], 'b0d-b1': [2.0], 'b1': [3.1]}, {'b0-b0d': [None], 'b0d-b1': [2.0], 'b1': [2.0]},
                {'b0-b0d': [1.0], 'b0d-b1': [2.0], 'b1': [None]}):
        with pytest.raises(RuntimeError):
            T.parts_add_up(bad)


def test_the_checkpoints_hold_b0d_only_when_asked_and_all_its_seeds(tmp_path):
    f = s3_file(tmp_path)
    first, now = T.s3_checkpoints(f), T.s3_checkpoints(f, True)
    assert len(first) == 24 and not any(r == 'b0d' for r, _ in first)
    assert len(now) == 27 and {k: v for k, v in now.items() if k[0] != 'b0d'} == first
    assert now[('b0d', 's667')][1] == T.SEG_CFG[1]
    assert now[('b0d', 's667')][2].endswith('/s3_b0d_s667/spunet-pandasetgt')
    with pytest.raises(ValueError, match='b0d'):
        T.s3_checkpoints(s3_file(tmp_path, ('s666', 's667')), True)


def points_files(tmp_path, same_density):
    rng = np.random.default_rng(0)
    obj, runs = {}, {}
    n = 60 * len(T.BINS)
    for dev in (0, 1):
        for c in T.IOU:
            obj['dev%d_%s' % (dev, c)] = {'n_pts': np.repeat([3, 20, 80, 300], 60).tolist(),
                                          'dist': rng.uniform(5, 70, n).tolist()}
    lab = {c: rng.integers(1, 9, n) for c in T.IOU}
    for r in T.seg_rows(same_density):
        for s in T.SEEDS:
            runs['%s_%s' % (r, s)] = {c: {'labelled': lab[c].tolist(), 'hits': rng.integers(0, lab[c] + 1).tolist()}
                                      for c in T.IOU}
    seg = {'objects': obj, 'runs': runs, 'checks': {}, 'checks_passed': True}
    if same_density:
        seg['same_density'] = True
    ap = lambda: {'ap': [50.0, 40.0], 'objects': 60}                  # noqa: E731
    det = {'checks': {}, 'checks_passed': True, 'rows': {r: {c: {
        'all': ap(), 'bins': [ap() for _ in T.BINS], 'ranges': [ap() for _ in T.RANGES]} for c in T.IOU}
        for r in T.DEVICE}}
    out = []
    for name, d in (('det', det), ('seg', seg)):
        f = tmp_path / ('%s_%s.json' % (name, same_density))
        f.write_text(json.dumps(d))
        out.append(str(f))
    return out, seg


def run_read(tmp_path, files, name):
    import argparse
    T.read(argparse.Namespace(read=files, out=str(tmp_path / name)))
    return json.loads((tmp_path / name).read_text())


def test_reading_with_b0d_adds_its_two_terms_and_leaves_the_others(tmp_path):
    files, seg = points_files(tmp_path, True)
    r = run_read(tmp_path, files, 'with.json')
    assert set(r['readings']['segmentation']) == set(T.TERMS) | {'b0-b0d', 'b0d-b1'}
    assert set(r['readings']['detection']) == set(T.TERMS)
    p = r['segmentation']['points']
    for c in T.IOU:
        for j in range(len(T.BINS)):
            total = np.add(p['b0-b0d'][c]['terms'][j], p['b0d-b1'][c]['terms'][j])
            assert np.allclose(total, p['b1'][c]['terms'][j], atol=1e-9)
    # the direction: b0's recall - b0d's, and b0d's - b1's
    o = {k: T.mean_recall(seg['runs'][k + '_s666']['Car']['labelled'], seg['runs'][k + '_s666']['Car']['hits'])[0]
         for k in ('b0', 'b0d', 'b1')}
    assert abs(p['b0-b0d']['Car']['overall'][0] - (o['b0'] - o['b0d'])) < 1e-9
    assert abs(p['b0d-b1']['Car']['overall'][0] - (o['b0d'] - o['b1'])) < 1e-9
    # the same runs without b0d: the five terms are the ones above
    old = {k: v for k, v in seg.items() if k != 'same_density'}
    old['runs'] = {k: v for k, v in seg['runs'].items() if not k.startswith('b0d_')}
    (tmp_path / 'old.json').write_text(json.dumps(old))
    q = run_read(tmp_path, [files[0], str(tmp_path / 'old.json')], 'without.json')
    assert set(q['segmentation']['points']) == set(T.TERMS)
    assert all(q['segmentation'][w][t] == r['segmentation'][w][t] for w in ('points', 'range') for t in T.TERMS)


def test_a_run_of_the_first_reading_that_changed_is_named():
    first = {'runs': {'b0_s666': [1], 'b1_s666': [2]}, 'objects': {'dev1_Car': [3]}}
    now = {'runs': {'b0_s666': [1], 'b1_s666': [2], 'b0d_s666': [9]}, 'objects': {'dev1_Car': [3]}}
    assert T.same_as_first(first, now) == []
    assert T.same_as_first(first, {'runs': {'b0_s666': [1]}, 'objects': {'dev1_Car': [4]}}) == \
        ['run b1_s666', 'objects dev1_Car']
