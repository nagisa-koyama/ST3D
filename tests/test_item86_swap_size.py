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


RATE = m.RATE_CHECKS[('PandarGT', 'C1')]['rate']


def make_res(gt_c1_scale=1.0, gt_r7=0.099, p64_c1=0.25, p64_r7=0.448, hook=(100679.0, 24719.0), unpaired=0,
             o_pts=None):
    """Synthetic sums: O has o_pts points per bin (100,000 each by default, so rounding stays below 1 %) and 1000 Cars in bin 0; PandarGT's C1 keeps
    RATE x gt_c1_scale per bin, Pandar64's keeps p64_c1 everywhere; R7 keeps the given Car share."""
    o_pts = o_pts or [100000] * NB
    res = {}
    for t in ('PandarGT', 'Pandar64'):
        car = [1000] + [0] * (NB - 1)
        o = {'pts': {'whole': list(o_pts), 'cone': list(o_pts)}, 'car': {'whole': car, 'cone': car},
             'ign': {'whole': [0] * NB, 'cone': [0] * NB}}

        def row(pts=None, car_f=None):
            v = {k: {r: list(x) for r, x in d.items()} for k, d in o.items()}
            if pts is not None:
                v['pts'] = {r: list(pts) for r in m.REGIONS}
            if car_f is not None:
                v['car'] = {r: [round(1000 * car_f)] + [0] * (NB - 1) for r in m.REGIONS}
            return v
        if t == 'PandarGT':
            c1 = [round(n * q * gt_c1_scale) for n, q in zip(o_pts, RATE)]
            r7 = gt_r7
        else:
            c1 = [round(n * p64_c1) for n in o_pts]
            r7 = p64_r7
        res[t] = {'rows': {'O': o, 'C1': row(pts=c1), 'R7': row(car_f=r7), 'P': row(pts=[round(0.04 * n) for n in o_pts])},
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
    r = m.read(make_res(p64_c1=0.05))
    assert r['steps']['density']['word'] == 'not larger on PandarGT'
    assert r['consistent'].startswith('not consistent')


def test_procedure_checks_at_their_tolerances():
    assert not m.problems_of(make_res(gt_c1_scale=1.05, gt_r7=0.118, p64_r7=0.477))
    assert ('PandarGT', 'C1') in m.problems_of(make_res(gt_c1_scale=1.12))
    assert ('PandarGT', 'R7') in m.problems_of(make_res(gt_r7=0.121))
    assert ('Pandar64', 'R7') in m.problems_of(make_res(p64_r7=0.40))


def test_pandargt_c1_with_exact_rates_passes_on_a_near_range_poor_frame_mix():
    """The smoke's frame mix (0-10 m share 0.129 against item 73's 0.152): exact per-bin rates give a total of 0.079,
    which the pre-amendment check (0.090 within 0.01) refused although the arm was right."""
    mix = [1290, 4470, 1790, 1120, 630, 380, 180, 150]
    res = make_res(o_pts=[100 * x for x in mix])
    assert ('PandarGT', 'C1') not in m.problems_of(res)
    tot = m.kept(res['PandarGT']['rows']['C1'], res['PandarGT']['rows']['O'], 'pts', 'cone')[0]
    assert tot == pytest.approx(0.0794, abs=0.0005)


def test_pandargt_c1_off_in_one_bin_is_refused():
    res = make_res()
    res["PandarGT"]["rows"]["C1"]["pts"]["cone"][1] = round(100000 * RATE[1] * 1.3)
    p = m.problems_of(res)
    assert any('bins [1]' in x for x in p[('PandarGT', 'C1')])


def test_hook_check_and_unpaired_frames_stop_the_reading():
    p = m.problems_of(make_res(hook=(100679.0, 26000.0)))
    assert ('Pandar64', 'C1') in p
    r = m.read(make_res(hook=None))
    assert r['steps']['density']['word'] == 'not read' and r['consistent'] == 'not read'
    assert ('Pandar64', 'C1') in m.problems_of(make_res(unpaired=1))
    assert m.read(make_res(hook=(100679.0, 24719.0)))['steps']['density']['word'] == 'larger on PandarGT'
