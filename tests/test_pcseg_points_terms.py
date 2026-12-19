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
