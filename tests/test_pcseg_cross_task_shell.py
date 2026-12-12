"""Object-level label-free selection by box surfaces (experiments_md 20261212_02)."""
import os
import sys

import numpy as np
import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools')
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
import _init_path  # noqa: F401,E402
import pcseg_cross_task_shell as T  # noqa: E402

cKDTree = pytest.importorskip('scipy.spatial').cKDTree


def test_eps_is_half_the_shift_that_reaches_the_iou():
    assert T.eps_of(1.931, 0.7) == pytest.approx(0.1704, abs=1e-4)
    assert T.eps_of(0.818, 0.5) == pytest.approx(0.1363, abs=1e-4)
    w, t = 1.931, 0.7
    s = 2 * T.eps_of(w, t)
    assert (w - s) / (w + s) == pytest.approx(t)


def test_surface_distance():
    half = np.array([1.0, 1.0, 1.0])
    q = np.array([[0, 0, 0], [1, 0, 0], [0.9, 0, 0], [2, 0, 0], [2, 2, 0], [0, 0, -1.5]], float)
    np.testing.assert_allclose(T.surface_distance(q, half), [-1, 0, -0.1, 1, np.sqrt(2), 0.5], atol=1e-12)


def test_box_frame_follows_the_heading():
    box = np.array([10.0, 5.0, 1.0, 4.0, 2.0, 1.5, np.pi / 2])        # length along +y after the turn
    p = np.array([[10.0, 7.0, 1.0], [11.0, 5.0, 1.0]])
    np.testing.assert_allclose(T.to_box_frame(p, box), [[2, 0, 0], [0, -1, 0]], atol=1e-12)
    np.testing.assert_allclose(T.surface_distance(T.to_box_frame(p, box), box[3:6] / 2), [0, 0], atol=1e-12)


def _face_points(box, n=50, seed=0, part=1.0):
    """Points on the +x face (local) of a box, the face a sensor on that side sees; `part` of its width and height."""
    rng = np.random.default_rng(seed)
    loc = np.stack([np.full(n, box[3] / 2), rng.uniform(-1, 1, n) * part * box[4] / 2,
                    rng.uniform(-1, 1, n) * part * box[5] / 2], 1)
    c, s = np.cos(box[6]), np.sin(box[6])
    return np.stack([c * loc[:, 0] - s * loc[:, 1], s * loc[:, 0] + c * loc[:, 1], loc[:, 2]], 1) + box[:3]


def test_shell_level_takes_the_best_box_on_whose_surface_a_point_lies():
    box = np.array([0, 0, 0, 4.0, 2.0, 1.6, 0.3])
    pts = np.vstack([_face_points(box, 20), [box[:3]]])                   # 20 on a face, the centre deep inside
    tree = cKDTree(pts)
    lv = T.shell_level(pts, tree, np.stack([box, box + [50, 0, 0, 0, 0, 0, 0]]), np.array([3, 9], np.uint8), 0.17)
    assert (lv[:20] == 3).all() and lv[20] == 0
    lv = T.shell_level(pts, tree, np.stack([box, box]), np.array([3, 7], np.uint8), 0.17)
    assert (lv[:20] == 7).all()


def test_a_box_shifted_by_more_than_e_loses_the_surface_but_keeps_the_points_inside():
    """The point that motivated B: a box pushed towards the sensor still holds the face points (A cannot tell), but they
    no longer lie on its surface (B can)."""
    from pcseg_cross_task_select import phi
    true = np.array([0, 0, 0, 4.0, 2.0, 1.6, 0.0])
    obj = _face_points(true, 200, part=0.5)                               # away from the face's edges
    rng = np.random.default_rng(1)
    bg = rng.uniform(-10, 10, (2000, 3)) + [0, 0, 0]
    bg = bg[np.abs(T.surface_distance(T.to_box_frame(bg, true), true[3:6] / 2)) > 0.5]
    pts = np.vstack([obj, bg])
    s = np.r_[np.ones(len(obj)), np.zeros(len(bg))]
    tree = cKDTree(pts)
    shifted = true + [0.3, 0, 0, 0, 0, 0, 0]                              # moved 0.3 m along +x: the face points inside
    inside_of = lambda b: (np.abs(T.to_box_frame(pts, b)) <= b[3:6] / 2 + 1e-9).all(1)   # noqa: E731
    assert inside_of(true)[:len(obj)].all() and inside_of(shifted)[:len(obj)].all()
    d_true = T.shell_level(pts, tree, true[None], np.array([1], np.uint8), 0.17) > 0
    d_shift = T.shell_level(pts, tree, shifted[None], np.array([1], np.uint8), 0.17) > 0

    def corr(d):
        return float(phi((d & (s > 0)).sum(), d.sum(), s.sum(), len(s)))
    assert corr(d_true) > 0.9 and corr(d_shift) < 0.1


@pytest.mark.parametrize('label,flag', [('ctl_s666+none', True), ('ctl_s666+crop', False), ('ln_s666', True),
                                        ('ctl115_s666', True), ('ctl115_s666+adabn', False)])
def test_unadapted(label, flag):
    assert T.unadapted(label) is flag


def test_fine_share_counts_only_the_fine_pairs():
    ap = np.array([80.0, 77.0, 70.0, 79.5, 40.0])
    assert T.fine_share(ap, ap) == (1.0, 4)            # 80-77, 77-70, 77-79.5, 70-79.5; 80-70 is a gap of 10
    assert T.fine_share(-ap, ap) == (0.0, 4)
    assert T.fine_share(ap, ap, lo=10, hi=1e9) == (1.0, 5)


def test_fine_share_pairs_listed():
    ap = np.array([80.0, 77.0, 70.0, 79.5, 40.0])
    i, j = np.triu_indices(5, 1)
    gap = np.abs(ap[i] - ap[j])
    assert T.fine_share(ap, ap)[1] == int(((gap >= 2) & (gap < 10)).sum())


def test_share_difference_of_a_criterion_with_itself_is_zero():
    rng = np.random.default_rng(0)
    ap = rng.uniform(60, 80, 20)
    runs = np.repeat(np.arange(5), 4)
    c = ap + rng.normal(0, 3, 20)
    assert T.share_difference(c, c, ap, runs, draws=200) == [0.0, 0.0, 0.0]
    assert T.share_difference(ap, -ap, ap, runs, draws=200) == [1.0, 1.0, 1.0]


def test_inside_training_sides():
    labels = ['a+none', 'a+plain', 'a+crop', 'b+none', 'b+mask', 'solo']
    runs = ['a', 'a', 'a', 'b', 'b', 'solo']
    ap = np.array([80.0, 74.0, 83.0, 79.0, 40.0, 60.0])
    crit = np.array([5.0, 4.0, 4.5, 3.0, 1.0, 9.0])                      # right on both losses, wrong on the gain
    assert T.inside_training(crit, ap, labels, runs) == {'gain': [0, 1], 'loss': [2, 2]}


@pytest.mark.parametrize('share,n,nt,others,word', [
    (0.9, 30, 5, {'A': (0.7, 0.05), 'C': (0.6, 0.1)}, 'reads'),
    (0.9, 30, 5, {'A': (0.7, -0.01), 'C': (0.6, 0.1)}, 'does not'),
    (0.9, 30, 5, {'A': (0.95, 0.05)}, 'does not'),
    (0.75, 30, 5, {'A': (0.5, 0.2)}, 'does not'),
    (0.9, 9, 5, {'A': (0.5, 0.2)}, 'not readable'),
    (0.9, 30, 2, {'A': (0.5, 0.2)}, 'not readable')])
def test_fine_verdict(share, n, nt, others, word):
    assert T.fine_verdict(share, n, nt, others).startswith(word)


def test_candidate_list():
    c = T.PF2PS
    assert len(c) == 34 and len({r for _, r, _ in c}) == 16
    assert len({p for _, _, p in c}) == 34 and len({lab for lab, _, _ in c}) == 34
    groups = {}
    for lab, run, _ in c:
        groups.setdefault(run, []).append(lab)
    four = [g for g in groups.values() if len(g) == 4]
    assert len(four) == 6 and all(sum(T.unadapted(x) for x in g) == 1 for g in four)
    assert all(p.endswith('result.pkl') and 'flash2spin' in p for _, _, p in c)


def test_pairs_name_their_partners_and_a_target_trained_one():
    for name, p in T.PAIRS.items():
        idx = sorted(i for q in p['groups'].values() for i in q)
        assert idx == list(range(len(p['partners'])))
        assert p['primary'] in p['groups'] and p['target_trained'] in p['groups']
        assert p['primary'] != p['target_trained']


def test_the_ap_is_scored_on_the_frames_of_its_reference():
    """39735: the AP was scored on the labelled frames only and missed item 79 (all val frames) by 2.5 AP."""
    seq_of = ['001', '001', '002', '002', '003', '003']
    labelled = {'001', '003'}.__contains__
    use, ap_use = T.frame_sets(seq_of, labelled, 'all')
    assert use == [0, 1, 4, 5] and ap_use == [0, 1, 2, 3, 4, 5]
    use, ap_use = T.frame_sets(seq_of, labelled, 'labelled')
    assert use == ap_use == [0, 1, 4, 5]
    use, ap_use = T.frame_sets(seq_of, labelled, 'all', max_frames=2)
    assert use == [0, 4] and ap_use == [0, 1, 2, 3, 4, 5]          # a quick check thins the statistic, never the AP
    with pytest.raises(ValueError):
        T.frame_sets(seq_of, labelled, 'some')


def test_each_pair_scores_the_ap_on_its_reference_frames():
    assert T.PAIRS['pf2ps']['ref_frames'] == 'all'                  # item 79: all 1,600 val frames
    assert T.PAIRS['ps2pf']['ref_frames'] == 'labelled'             # part B: the 1,200 labelled frames
