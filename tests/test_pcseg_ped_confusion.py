"""tools/analysis/pcseg_ped_confusion.py (experiments_md episodes/20261225_18 §3): the split of an IoU term, the class
groups, the scan-line count, the matched difference and the declared readings. CPU only, synthetic data."""
import os
import sys

import numpy as np
import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_ped_confusion as C  # noqa: E402
import pcseg_points_terms as T  # noqa: E402
from pcseg.class_map import PANDASET_SCALR17_NAMES as NAMES  # noqa: E402


def iou(m, k):
    return m[k, k] / (m[k].sum() + m[:, k].sum() - m[k, k])


def test_the_two_parts_add_up_to_the_iou_term():
    rng = np.random.default_rng(0)
    for _ in range(20):
        ref = rng.integers(1, 1000, (5, 5)).astype(np.int64)
        arm = rng.integers(1, 1000, (5, 5)).astype(np.int64)
        arm[2] = np.array([10, 20, 0, 30, 40])
        arm[2, 2] = ref[2].sum() - 100                         # same ground-truth total for class 2
        miss, fp = C.split_term(ref, arm, 2)
        assert abs(miss + fp - 100 * (iou(ref, 2) - iou(arm, 2))) < 1e-9


def test_only_misses_or_only_false_positives():
    ref = np.array([[90, 10], [0, 100]])
    miss_only = np.array([[70, 30], [0, 100]])                 # class 0 loses points, gains no false positive
    m, f = C.split_term(ref, miss_only, 0)
    assert m > 0 and f == 0
    fp_only = np.array([[90, 10], [50, 50]])
    m, f = C.split_term(ref, fp_only, 0)
    assert m == 0 and f > 0
    with pytest.raises(ValueError):
        C.split_term(ref, np.array([[70, 10], [0, 100]]), 0)   # another ground truth


@pytest.mark.parametrize('cls', ['pedestrian', 'car'])
def test_groups_cover_every_other_class_once(cls):
    g = C.group_ids(NAMES, cls)
    ids = [i for v in g.values() for i in v]
    assert len(ids) == len(set(ids)) == len(NAMES) - 1 and NAMES.index(cls) not in ids
    assert ('pedestrian' in g) == (cls == 'car')


def test_group_changes_are_percent_of_the_ground_truth_and_keep_the_direction():
    names = ['pedestrian', 'vegetation', 'car']
    groups = {'static objects': [1], 'vehicles': [2]}
    ref = np.array([[80, 15, 5], [0, 100, 0], [4, 0, 96]])
    arm = np.array([[60, 35, 5], [10, 90, 0], [2, 0, 98]])
    miss, fp = C.group_changes(ref, arm, names.index('pedestrian'), groups)
    assert miss == {'static objects': 20.0, 'vehicles': 0.0}   # row of the ground truth: points lost to vegetation
    assert fp == {'static objects': 10.0, 'vehicles': -2.0}    # column: points of other classes called pedestrian


def test_readings_one_and_two():
    assert C.side_reading([1.0, 1.0, 1.0], [1, 1, 1])[0] == 'term not readable'
    assert C.side_reading([6.0, 6.0, 6.0], [4.0, 4.0, 4.0])[0] == 'misses'
    assert C.side_reading([6.0, 6.0, 6.0], [2.0, 2.0, 2.0])[0] == 'false positives'
    assert C.side_reading([6.0, 6.0, 6.0], [3.0, 3.0, 3.0])[0] == 'both'
    assert C.static_reading([3.0] * 3, [6.0] * 3)[0].startswith('agrees')
    assert C.static_reading([3.0] * 3, [7.0] * 3)[0].startswith('only a part')
    assert C.static_reading([1.0] * 3, [1.0] * 3)[0].endswith('not supported')
    assert C.static_reading([-3.0] * 3, [6.0] * 3)[0].endswith('not supported')
    assert C.static_reading([3.0] * 3, [-1.0] * 3) == ('only a part of the misses', None)


def sweep(n_lines, per_line=200, amp=10.0, offsets=(-C.SECTOR_STEP, 0.0, C.SECTOR_STEP)):
    """A sensor that sweeps back and forth; each firing sends three rays about SECTOR_STEP apart. Returns azimuth, time
    and 3 * line + sector."""
    phi = np.concatenate([np.linspace(-amp, amp, per_line) * (1 if k % 2 == 0 else -1) for k in range(n_lines)])
    line = np.repeat(np.arange(n_lines), per_line)
    t = np.arange(len(phi)) * 0.4 / per_line
    az = (phi[:, None] + np.array(offsets)[None]).ravel()
    return az, np.repeat(t, 3), (3 * line[:, None] + np.arange(3)[None]).ravel()


def same_partition(a, b):
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))


@pytest.mark.parametrize('offsets', [(-C.SECTOR_STEP, 0.0, C.SECTOR_STEP), (-19.6, 0.0, 18.8), (-21.0, 0.0, 22.0)])
def test_scan_lines_of_a_full_sweep(offsets):
    """The sectors need not be equally far apart: VAL 101/43 (18.9 deg on one side) gave 2,086 lines when the three were
    followed as one."""
    az, t, line = sweep(12, offsets=offsets)
    got = C.scan_lines(az, t)
    assert C.lines_per_sector(got) == [12, 12, 12]
    inner = np.abs(np.repeat(az.reshape(-1, 3)[:, 1], 3)) < 9.8              # a turn's own firing may go to either line
    assert same_partition(got[inner], line[inner]) and (got % 3 == line % 3).all()


def test_a_sector_that_sweeps_past_its_nominal_border_stays_one_sector():
    """VAL 101/42: on the bottom rows the middle sector reaches 12.4 deg; with a limit of 11.5 deg its points went to the
    left sector and back at every firing (459 'lines')."""
    az, t, line = sweep(12, amp=12.4, offsets=(-18.9, 0.0, 18.6))
    assert C.lines_per_sector(C.scan_lines(az, t)) == [12, 12, 12]


def test_scan_lines_survive_missing_returns_noise_and_empty_stretches():
    az, t, line = sweep(20)
    rng = np.random.default_rng(1)
    keep = rng.random(len(az)) < 0.4
    keep &= ~((line // 3 >= 8) & (line // 3 < 11))             # nothing returned for three whole lines
    keep &= ~((line % 3 == 2) & (line // 3 >= 14) & (line // 3 < 17))        # one sector looks at the sky
    noisy = az + rng.normal(0, 0.03, len(az))
    got = C.scan_lines(noisy[keep], t[keep])
    inner = np.abs(np.repeat(az.reshape(-1, 3)[:, 1], 3))[keep] < 8.5
    assert same_partition(got[inner], line[keep][inner])


def test_an_object_crossed_by_three_lines_counts_three():
    az, t, _ = sweep(5)
    got = C.scan_lines(az, t)
    k = np.repeat(np.arange(5), 600)
    box = (np.abs(az - 5.0) < 0.3) & (k >= 1) & (k <= 3)       # a narrow object, a few points per line
    border = np.abs(az - 9.9) < 0.6                            # an object on a border, seen by two sectors
    assert C.lines_per_object(np.stack([box, border]), got, sectors=True).tolist() == [3, 5]
    assert C.lines_per_object(border[None], got).tolist() == [10]


@pytest.mark.parametrize('seq,frame', [('002', 10), ('019', 40), ('064', 60), ('101', 43)])
def test_lines_of_a_moving_frame_need_the_pose_at_each_points_time(seq, frame):
    """The first version took the azimuth from the frame's one pose: 43,696 'lines' in 019/40, where the car moves.
    101/43: near returns on the bottom rows, where the sectors come closer (geometry only, no label is read)."""
    from pcseg_render_common import ROOT
    if not os.path.isdir(os.path.join(ROOT, seq)):
        pytest.skip('no PandaSet here')
    az, el, t = C.gt_angles(ROOT, seq, frame)
    line = C.line_ids(1, ROOT, seq, frame, len(az))            # raises outside LINES_PER_FRAME
    m = np.abs(az) < 0.5
    for i in np.unique(line[m]):                               # inside one line, one degree of azimuth
        e = el[m & (line == i)]
        assert np.percentile(e, 90) - np.percentile(e, 10) < 0.15


def test_lines_per_object_ignores_points_without_a_line():
    inside = np.array([[1, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]], bool)
    assert C.lines_per_object(inside, np.array([3, 3, 5, -1])).tolist() == [2, 1, 0]


def test_line_bins():
    assert C.T.bin_of([0, 1, 2, 3, 4, 5, 8, 9, 50], C.LINE_BINS).tolist() == [-1, 0, 0, 1, 1, 2, 2, 3, 3]


def test_matching_removes_a_difference_that_comes_from_the_matched_quantity():
    # the term depends on the second bin alone (10 far, 0 near); pedestrians are mostly far, cars mostly near
    pm = np.array([1] * 80 + [0] * 20)
    cm = np.array([1] * 20 + [0] * 80)
    ped, car = 10.0 * pm, 10.0 * cm
    zero = np.zeros(100, int)
    d, p, cov, cells = C.matched_difference(ped, car, zero, pm, zero, cm)
    assert d == 0 and p == pytest.approx(6.0) and cov == 1.0 and len(cells) == 2
    assert C.matched_reading([d] * 3, [p] * 3, cov) == 'the difference is explained by the matched quantity'
    # a true class difference stays
    d, p, cov, _ = C.matched_difference(ped + 4, car, zero, pm, zero, cm)
    assert d == pytest.approx(4.0)
    assert C.matched_reading([d] * 3, [p] * 3, cov) == 'the difference remains'


def test_cells_need_both_classes_and_the_rest_counts_against_the_coverage():
    pm, cm = np.array([0] * 30 + [1] * 70), np.array([0] * 100)
    d, p, cov, cells = C.matched_difference(np.ones(100), np.zeros(100), np.zeros(100, int), pm, np.zeros(100, int), cm)
    assert cov == 0.3 and len(cells) == 1 and d == p == 1.0
    assert C.matched_reading([5.0] * 3, [5.0] * 3, cov).startswith('cannot be read')
    assert C.matched_difference(np.ones(5), np.ones(5), np.zeros(5, int), np.zeros(5, int), np.zeros(5, int),
                                np.zeros(5, int)) == (None, None, 0.0, [])


def test_matched_reading_follows_the_declared_table():
    assert C.matched_reading([5.0] * 3, [1.0] * 3, 0.9) == 'no difference to explain'
    assert C.matched_reading([-5.0] * 3, [-4.0] * 3, 0.9) == 'the difference remains'
    assert C.matched_reading([-5.0] * 3, [4.0] * 3, 0.9) == 'unclear'
    assert C.matched_reading([9.0, 1.0, -1.0], [4.0] * 3, 0.9) == 'unclear'


@pytest.mark.parametrize('identity', [False, True])
def test_reading_with_the_same_density_row(tmp_path, monkeypatch, identity):
    """20261226_02 §3: b1's term split into b0 - b0d and b0d - b1. With b0d equal to b0 the first is 0 and the second is
    b1's term; the terms of the first reading do not change with b0d in the files."""
    import argparse
    import json
    names = list(NAMES)
    rng = np.random.default_rng(1)
    k = len(names)
    gt = rng.integers(5000, 20000, k)

    def matrix():
        return np.stack([rng.multinomial(g, rng.dirichlet(np.where(np.arange(k) == i, 20, 0.5)))
                         for i, g in enumerate(gt)]).astype(np.int64)
    n = 60 * len(T.BINS)
    lab = {c: rng.integers(1, 9, n) for c in C.CLASSES}
    mats, runs, raw = {}, {}, {}
    for r in list(T.DEVICE) + ['b0d']:
        for s in T.SEEDS:
            src = ('b0', s) if identity and r == 'b0d' else None
            mats[(r, s)] = mats[src] if src else matrix()
            runs['%s_%s' % (r, s)] = runs['%s_%s' % src] if src else {
                c: {'labelled': lab[c].tolist(), 'hits': rng.integers(0, lab[c] + 1).tolist()} for c in C.CLASSES}
            raw['%s_%s' % (r, s)] = raw['%s_%s' % src] if src else rng.integers(0, 99, 64).tolist()
    objects = {'dev%d_%s' % (d, c): {'n_pts': np.repeat([3, 20, 80, 300], 60).tolist(),
                                     'dist': np.tile([10.0, 30.0], n // 2).tolist(),
                                     'lines': np.tile([2, 6], n // 2).tolist()} for d in (0, 1) for c in C.CLASSES}
    (tmp_path / 'seg.json').write_text(json.dumps({'runs': runs}))
    asked = []
    monkeypatch.setattr(C, 'recorded', lambda nm, f=T.S3_FILE, sd=False: asked.append((f, sd)) or {
        key: m for key, m in mats.items() if sd or key[0] != 'b0d'})
    out = {}
    for sd in (True, False):
        fr = {'names': names, 'checks': {}, 'checks_passed': True, 'objects': objects, 'raw_predicted_pedestrian': raw,
              'seg_points': str(tmp_path / 'seg.json')}
        if sd:
            fr.update({'same_density': True, 's3_file': 'new.json'})
        (tmp_path / 'fr.json').write_text(json.dumps(fr))
        C.read(argparse.Namespace(read=str(tmp_path / 'fr.json'), out=str(tmp_path / ('%s.json' % sd))))
        out[sd] = json.loads((tmp_path / ('%s.json' % sd)).read_text())
    assert asked == [('new.json', True), (T.S3_FILE, False)]
    for part in ('sides', 'misses', 'false_positives', 'raw_false_positives', 'matched'):
        assert set(out[True][part]) == set(T.TERMS) | {'b0-b0d', 'b0d-b1'} and set(out[False][part]) == set(T.TERMS)
        assert all(out[True][part][t] == out[False][part][t] for t in T.TERMS)
    for c, name in C.CLASSES.items():
        x = {t: out[True]['sides'][t][c]['term'] for t in ('b0-b0d', 'b0d-b1', 'b1')}
        assert np.allclose(np.add(x['b0-b0d'], x['b0d-b1']), x['b1'], atol=1e-9)
        i = names.index(name)
        want = [100 * (iou(mats[('b0', s)], i) - iou(mats[('b0d', s)], i)) for s in T.SEEDS]
        assert np.allclose(x['b0-b0d'], want, atol=1e-9)                               # reference - swapped row
        if identity:
            assert x['b0-b0d'] == [0.0] * 3 and np.allclose(x['b0d-b1'], x['b1'], atol=1e-9)
