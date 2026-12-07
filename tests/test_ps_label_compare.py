"""ps_label_compare (experiments_md T05 §5 item 108): equal files pass; any change a code drift could make to the labels
(a frame lost, a class or sentinel changed, boxes added or moved, an ignore band turned positive) fails."""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import ps_label_compare as m  # noqa: E402


def _files(n=300, seed=0):
    r = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        k = int(r.integers(2, 12))
        b = np.zeros((k, 9))
        b[:, :7] = r.normal(size=(k, 7)) * 10
        b[:, 7] = r.choice([1, 2, 3, -1, -2, -3, -99], size=k)
        b[:, 8] = r.uniform(0.1, 0.9, size=k)
        out['f%04d' % i] = {'gt_boxes': b, 'cls_scores': b[:, 8].copy()}
    return out


def _copy(d):
    return {k: {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in d.items()}


def test_identical_and_reordered_files_pass():
    a = _files()
    b = _copy(a)
    for v in b.values():                       # row order inside a frame does not matter
        v['gt_boxes'] = v['gt_boxes'][::-1].copy()
    assert m.compare(a, b)['pass']


def test_tiny_float_noise_passes_but_a_moved_box_does_not_count_as_identical():
    a = _files()
    b = _copy(a)
    for v in b.values():
        v['gt_boxes'][:, :7] += 1e-5
    assert m.compare(a, b)['pass']
    c = _copy(a)
    c['f0000']['gt_boxes'][0, 0] += 0.5
    r = m.compare(a, c)
    assert r['frames_value_diff'] == 1 and r['pass']   # one frame of 300 (0.3 %) stays within the 99 % rule


def test_a_missing_frame_fails():
    a = _files()
    b = _copy(a)
    del b['f0007']
    assert not m.compare(a, b)['pass']


def test_ignore_band_turned_positive_fails():
    a = _files()
    b = _copy(a)
    for v in b.values():                       # the CenterHead bug's shape: negative labels read as classes
        v['gt_boxes'][:, 7] = np.abs(v['gt_boxes'][:, 7])
    r = m.compare(a, b)
    assert not r['pass'] and r['totals_disagree']


def test_sentinel_minus_99_changed_fails():
    a = _files()
    b = _copy(a)
    for v in b.values():
        g = v['gt_boxes']
        g[g[:, 7] == -99, 7] = -1
    assert not m.compare(a, b)['pass']


def test_many_frames_with_an_extra_box_fail():
    a = _files()
    b = _copy(a)
    for k in list(b)[:30]:                      # 10 % of frames gain one box
        g = b[k]['gt_boxes']
        b[k]['gt_boxes'] = np.vstack([g, g[:1]])
    r = m.compare(a, b)
    assert r['frames_count_diff'] == 30 and not r['pass']


def test_main_reads_pickles_and_exits_by_verdict(tmp_path):
    a = _files(50)
    pa, pb = tmp_path / 'a.pkl', tmp_path / 'b.pkl'
    pickle.dump(a, open(pa, 'wb'))
    pickle.dump(_copy(a), open(pb, 'wb'))
    assert m.main([str(pa), str(pb), '--out', str(tmp_path / 'r.json')]) == 0
    b = _copy(a)
    del b['f0001']
    pickle.dump(b, open(pb, 'wb'))
    assert m.main([str(pa), str(pb)]) == 1



def test_amended_bar_from_a_same_code_pair():
    """Item 108: count differences that keep every total (a box near a cut kept in one frame, dropped in another) fail the
    0.99 default but pass a bar set from a same-code pair, and fail once they exceed that pair's count differences."""
    a = _files()
    b = _copy(a)
    keys = list(b)
    for i in range(0, 40, 2):                   # 40 frames change count, totals unchanged
        src, dst = b[keys[i]]['gt_boxes'], b[keys[i + 1]]['gt_boxes']
        b[keys[i + 1]]['gt_boxes'] = np.vstack([dst, src[:1]])
        b[keys[i]]['gt_boxes'] = src[1:]
    r = m.compare(a, b)
    assert r['frames_count_diff'] == 40 and not r['totals_disagree'] and not r['pass']
    assert m.compare(a, b, min_identical=0.76, max_count_diff=40)['pass']
    assert not m.compare(a, b, min_identical=0.76, max_count_diff=39)['pass']
    assert not m.compare(a, b, min_identical=0.90, max_count_diff=40)['pass']   # 260 / 300 = 0.867 identical
    c = _copy(a)
    del c['f0003']
    assert not m.compare(a, c, min_identical=0.0, max_count_diff=10 ** 6)['pass']   # the frame set still binds
