"""Item 89's gap arithmetic (tools/analysis/item89_read.py; experiments_md 20261003_05 §5 item 89). Run from the repo root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item89_read as m  # noqa: E402


def ctl(car, ped):
    return dict(car=[car, car / 2], ped=[ped, ped / 2], how='test')


def test_gap_first_seed_oracle_mean_and_control_seed_mean():
    ctrl = {t: {} for t in m.TARGETS}
    ctrl['KITTI'] = {666: ctl(41.57, 2.39), 667: ctl(31.76, 0.54), 668: ctl(33.61, 1.87)}
    ctrl['PandarGT'] = {666: ctl(5.0, 1.0)}
    orc = {('KITTI', 'O'): {666: ([80.33, 70.0], [43.56, 38.0]), 667: ([78.79, 68.0], [45.58, 40.0])},
           ('PandarGT', 'O'): {666: ([81.75, 67.0], [46.25, 36.0]), 667: ([81.50, 68.0], [45.31, 35.0])}}
    res = m.gaps(ctrl, orc)
    k = res['KITTI']
    assert k['gap_car'] == pytest.approx(80.33 - 41.57) and k['gap_ped'] == pytest.approx(43.56 - 2.39)
    assert k['gap_car_oracle_mean'] == pytest.approx((80.33 + 78.79) / 2 - 41.57)
    assert k['control_ped_seed_mean'] == pytest.approx((2.39 + 0.54 + 1.87) / 3)
    g = res['PandarGT']
    assert g['gap_car'] == pytest.approx(76.75) and 'control_car_seed_mean' not in g
    assert 'gap_car' not in res['Lyft-40']                      # no control, no gap
    text = m.report(res, ['PandarGT control: item 89 evaluation not available'])
    assert 'not read: PandarGT' in text and 'gap Car BEV: oracle s666 - control s666 = 38.76' in text


def test_waymo_beside_uses_the_1x6_oracle():
    ctrl = {t: {} for t in m.TARGETS}
    ctrl['Waymo'] = {666: ctl(2.2001, 0.5)}
    orc = {('Waymo', 'O'): {666: ([65.63, 51.0], [60.68, 54.0])}, ('Waymo', 'O_1x6'): {666: ([65.92, 51.8], [62.61, 56.0])}}
    res = m.gaps(ctrl, orc)
    assert res['Waymo']['gap_car'] == pytest.approx(65.63 - 2.2001)
    assert res['Waymo']['beside_O_1x6']['car'] == pytest.approx(65.92 - 2.2001)
