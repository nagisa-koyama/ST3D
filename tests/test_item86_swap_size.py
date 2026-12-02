"""Item 86's counting and reading (tools/analysis/item86_swap_size.py; experiments_md 20261003_05 §5 item 86)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item86_swap_size as m  # noqa: E402

NB = len(m.EDGES) - 1


def box(x, y, label):
    return [x, y, 0.0, 4.0, 2.0, 1.5, 0.0, label]


def test_ignore_footprint_and_other_classes_are_not_car_positives():
    boxes = np.array([box(15, 0, 1), box(25, 0, m.IGNORE), box(35, 0, 2), box(45, 0, -1)])
    c = m.frame_counts(np.zeros((1, 4)) + [5, 0, 0, 0], boxes, car_label=1)
    assert sum(c['car']['whole']) == 1 and c['car']['whole'][1] == 1
    assert sum(c['ign']['whole']) == 1 and c['ign']['whole'][2] == 1


def test_cone_is_front_thirty_degrees_about_the_loader_origin():
    pts = np.array([[10.0, 0.0, 0, 0], [10.0, 5.0, 0, 0], [10.0, 6.0, 0, 0], [-10.0, 0.0, 0, 0], [0.0, 15.0, 0, 0]])
    c = m.frame_counts(pts, None, car_label=1)
    # atan(5/10) = 26.6 deg is inside, atan(6/10) = 31.0 deg and the rear / side points are outside
    assert sum(c['pts']['whole']) == 5 and sum(c['pts']['cone']) == 2
    assert sum(c['car']['whole']) == 0


def test_no_boxes_gives_zero_counts():
    c = m.frame_counts(np.array([[1.0, 1.0, 0, 0]]), np.zeros((0, 8)), car_label=1)
    assert c['car'] == {'whole': [0] * NB, 'cone': [0] * NB}


def _rows(o_pts, r_pts, o_car, r_car):
    z = [0] * NB

    def row(p, c):
        return {'pts': {'whole': p, 'cone': p}, 'car': {'whole': c, 'cone': c}, 'ign': {'whole': z, 'cone': z}}
    return row(o_pts, o_car), row(r_pts, r_car)


def test_kept_totals_and_empty_bins():
    o, r = _rows([10, 0] + [0] * (NB - 2), [4, 0] + [0] * (NB - 2), [0] * NB, [0] * NB)
    tot, per = m.kept(r, o, 'pts', 'whole')
    assert tot == pytest.approx(0.4) and per[0] == pytest.approx(0.4) and per[1] is None
    assert m.kept(r, o, 'car', 'whole')[0] is None


def make_res(gt_c1=0.09, gt_r7=0.099, p64_c1=0.25, p64_r7=0.448, hook=(100679.0, 24719.0), unpaired=0):
    res = {}
    for t, c1, r7 in (('PandarGT', gt_c1, gt_r7), ('Pandar64', p64_c1, p64_r7)):
        base = [1000] + [0] * (NB - 1)
        o = {'pts': {'whole': base, 'cone': base}, 'car': {'whole': base, 'cone': base},
             'ign': {'whole': [0] * NB, 'cone': [0] * NB}}

        def scaled(kind, f):
            v = {k: {r: list(x) for r, x in d.items()} for k, d in o.items()}
            v[kind] = {r: [round(1000 * f)] + [0] * (NB - 1) for r in m.REGIONS}
            return v
        res[t] = {'rows': {'O': o, 'C1': scaled('pts', c1), 'R7': scaled('car', r7), 'P': scaled('pts', 0.04)},
                  'hooks': {}, 'unpaired': {'C1': unpaired}, 'frames': 10, 'stride': 10, 'train_frames': 100}
    if hook is not None:
        res['Pandar64']['hooks']['C1'] = {'src_pts_per_frame': hook[0], 'tgt_pts_per_frame': hook[1], 'rate': [0.1, 1.0]}
    return res


def test_reading_larger_on_pandargt_for_both_steps_is_consistent():
    r = m.read(make_res())
    assert not r['problems']
    assert r['steps']['density']['word'] == 'larger on PandarGT'
    assert r['steps']['label range']['word'] == 'larger on PandarGT'
    assert r['consistent'].startswith('consistent')
    assert r['beside']['PandarGT']['cone'][0] == pytest.approx(0.04)


def test_reading_one_step_reversed_is_not_consistent():
    r = m.read(make_res(p64_c1=0.085))
    assert r['steps']['density']['word'] == 'not larger on PandarGT'
    assert r['consistent'].startswith('not consistent')


def test_procedure_checks_at_their_tolerances():
    assert not m.problems_of(make_res(gt_c1=0.099, gt_r7=0.118, p64_r7=0.477))
    assert ('PandarGT', 'C1') in m.problems_of(make_res(gt_c1=0.101))
    assert ('PandarGT', 'R7') in m.problems_of(make_res(gt_r7=0.121))
    assert ('Pandar64', 'R7') in m.problems_of(make_res(p64_r7=0.40))


def test_hook_check_and_unpaired_frames_stop_the_reading():
    p = m.problems_of(make_res(hook=(100679.0, 26000.0)))
    assert ('Pandar64', 'C1') in p
    r = m.read(make_res(hook=None))
    assert r['steps']['density']['word'] == 'not read' and r['consistent'] == 'not read'
    assert ('Pandar64', 'C1') in m.problems_of(make_res(unpaired=1))
    assert m.read(make_res(hook=(100679.0, 24719.0)))['steps']['density']['word'] == 'larger on PandarGT'
