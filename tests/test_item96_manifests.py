"""Item 96 (experiments_md T05 §5 item 96): the AdaBN log reader that builds item 82's seed-668 KITTI AdaBN manifest."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item96_manifests as m  # noqa: E402


def _block(wid, tag, bev, d3, other_first=True):
    lines = ['wandb: Run data is saved locally in /home/koyama/code/ST3D/tools/wandb/run-20261204_200000-%s' % wid,
             '[2026-12-04 20:00:01,000  adabn_eval.py 107  INFO]  extra_tag        %s' % tag,
             '[2026-12-04 20:00:01,000  adabn_eval.py 107  INFO]  eval_tag         %s' % tag]
    if other_first:   # the first-pass Car AP_R40 block must be the row's, and the other classes must not be read
        lines += ['Pedestrian AP_R40@0.50, 0.50, 0.50:', 'bbox AP:1.0, 2.0, 3.0', 'bev  AP:9.0, 9.5, 9.9',
                  '3d   AP:8.0, 8.5, 8.9']
    lines += ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:90.1, 89.2, 88.3', 'bev  AP:%.4f, %.4f, 1.0' % (bev + 5, bev),
              '3d   AP:%.4f, %.4f, 2.0' % (d3 + 5, d3), 'Car AP_R40@0.70, 0.50, 0.50:', 'bbox AP:90.1, 89.2, 88.3',
              'bev  AP:99.0, 98.0, 97.0', '3d   AP:99.0, 98.0, 97.0']
    return lines


def test_adabn_blocks_take_the_moderate_column_of_each_rows_first_car_block():
    L = (_block('aaaaaaaa', 'i96_K_O_s666_26843', 80.3124, 70.451) + _block('bbbbbbbb', 'i96_K_P_s668_38100', 61.5, 44.25)
         + ['wandb: Run data is saved locally in /x/run-20261204_200500-cccccccc'])
    b = m.adabn_blocks(L)
    assert b == {'i96_K_O_s666_26843': [80.3124, 70.451, 'aaaaaaaa'], 'i96_K_P_s668_38100': [61.5, 44.25, 'bbbbbbbb']}


def test_a_row_without_a_result_is_absent():
    L = _block('aaaaaaaa', 'i96_K_O_s666_26843', 80.3, 70.4)[:3] + _block('bbbbbbbb', 'i96_K_L_s668_38102', 55.0, 40.0)
    assert sorted(m.adabn_blocks(L)) == ['i96_K_L_s668_38102']
