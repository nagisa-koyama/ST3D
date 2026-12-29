"""Item 74p's block parser, gate and words (tools/analysis/item74_pedestrian.py; experiments_md 20261003_05 §5, under item
74c), on synthetic logs. Run from the repo root."""
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item74_pedestrian as m  # noqa: E402


def block(car, ped, ped3d, with_ped=True):
    t = ['Car AP@0.70, 0.70, 0.70:', 'bev  AP:1.0, 2.0, 3.0',
         'Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:90.0, 89.0, 88.0', 'bev  AP:%.4f, %.4f, 70.0' % (car + 9, car),
         '3d   AP:50.0, 40.0, 30.0', 'aos  AP:1, 1, 1',
         'Car AP_R40@0.70, 0.50, 0.50:', 'bev  AP:99.0, 98.0, 97.0']
    if with_ped:
        t += ['Pedestrian AP@0.50, 0.50, 0.50:', 'bev  AP:11.0, 12.0, 13.0',
              'Pedestrian AP_R40@0.50, 0.50, 0.50:', 'bbox AP:60.0, 55.0, 50.0',
              'bev  AP:40.0, %.4f, 30.0' % ped, '3d   AP:30.0, %.4f, 20.0' % ped3d, 'aos  AP:1, 1, 1',
              'Pedestrian AP_R40@0.50, 0.25, 0.25:', 'bev  AP:77.0, 76.0, 75.0']
    return '\n'.join(t)


def test_blocks_take_the_moderate_column_of_the_right_headers():
    b = m.blocks(block(73.342, 28.552, 21.3814))
    assert b == [dict(car_bev=73.342, ped_bev=28.552, ped_3d=21.3814)]   # not AP@ (11-path) nor the 0.25 block


def test_blocks_keep_order_and_carriage_returns_and_a_block_without_pedestrian():
    text = block(35.4755, 10.0, 5.0) + '\r' + block(63.0041, 20.0, 9.0, with_ped=False) + '\n' + block(63.0041, 21.0, 9.5)
    b = m.blocks(text)
    assert [x['car_bev'] for x in b] == [35.4755, 63.0041, 63.0041]
    assert b[1]['ped_bev'] is None                    # the next block's Pedestrian is never borrowed
    assert m.pick(b, 63.0041)['ped_bev'] == 21.0       # the block without Pedestrian cannot pass
    assert m.pick(b, 35.4755)['ped_bev'] == 10.0
    assert m.pick(b, 35.50) is None                    # outside the 0.01 gate


def test_passing_blocks_must_agree():
    b = m.blocks(block(50.0, 10.0, 5.0) + '\n' + block(50.005, 12.0, 5.0))
    with pytest.raises(ValueError):
        m.pick(b, 50.0)


def test_words_with_and_without_floor():
    assert m.word([30.0, 31.0, 32.0], [20.0, 21.0, 22.0], 2.0)[1] == 'beats'
    assert m.word([30.0, 31.0, 32.0], [20.0, 21.0, 22.0], 12.0)[1] == 'no verdict'   # d 10 under a floor of 12
    assert m.word([21.0], [20.0], None)[1] == 'level'
    assert m.word([10.0, 11.0, 12.0], [20.0, 21.0, 22.0], 2.0)[1] == 'below'
    assert m.word([30.0, 19.0, 32.0], [20.0, 21.0, 22.0], 2.0)[1] == 'no verdict'    # one seed under the reference
    d, w = m.word([24.0], [20.0], None)
    assert abs(d - 4.0) < 1e-9 and w == 'no verdict'


def test_readings_skip_unread_rows_and_use_bn_ada_spread_as_floor():
    out = [dict(pair='X', arm='BN_none', seed=s, read=True, ped_bev=v, ped_3d=1.0) for s, v in ((1, 10.0), (2, 12.0))]
    out += [dict(pair='X', arm='BN_ada', seed=s, read=True, ped_bev=v, ped_3d=1.0) for s, v in ((1, 20.0), (2, 23.0))]
    out += [dict(pair='X', arm='LN', seed=1, read=True, ped_bev=30.0, ped_3d=2.0),
            dict(pair='X', arm='LN', seed=2, read=False)]
    r = m.readings(out)
    assert len(r) == 1 and r[0]['floor'] == 3.0 and r[0]['seeds'] == [1]
    assert r[0]['BN_ada'][1] == 'beats' and abs(r[0]['BN_ada'][0] - 8.5) < 1e-9
