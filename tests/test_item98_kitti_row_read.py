"""Item 98 (experiments_md T05 §5 item 98): the KITTI row reader (tools/analysis/item98_kitti_row_read.py). It must
reproduce the x4 KITTI oracle 38484's gate value (79.58 / 69.63, the mean of the in-run epoch-152 evaluation 79.47 / 69.56
and the re-scoring 79.70 / 69.70) from its log, and refuse a log whose procedure differs (bug_prevention_checklist rule 9):
another config, an uncropped or non-KITTI evaluation, a missing epoch, a missing re-scoring, or a re-scoring of another
run's checkpoint."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_kitti_row_read as m  # noqa: E402

RUN1, RUN2 = 'abcd1234', 'efgh5678'


def _block(hdr, bev, d3):
    return [hdr, 'bbox AP:90.0000, 88.0000, 85.0000', 'bev  AP:%.4f, %.4f, %.4f' % (bev + 9, bev, bev - 2),
            '3d   AP:%.4f, %.4f, %.4f' % (d3 + 9, d3, d3 - 3), 'aos  AP:89.0000, 87.0000, 84.0000']


def log(row='P', job='40001', cfg=None, scfg=None, run_ckpt=RUN1, epoch=152, tag=None, dataset='KittiDataset', fov='True',
        filt='True', inrun=(70.0, 60.0), r2=(71.0, 61.0), ped=(40.0, 35.0)):
    cfg = cfg or m.CFGS[row]
    scfg = scfg or cfg
    tag = tag or 'i98_K_%s_x4_s666_%s_r2' % (row, job)
    L = ['wandb: Run data is saved locally in /storage/wandb/run-20261207_050000-%s' % RUN1,
         '[2026-12-07 05:00:01,000  train.py 172  INFO]  cfg_file         %s' % cfg,
         '[2026-12-07 05:00:01,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.DATASET: %s' % dataset,
         '[2026-12-07 05:00:01,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.DATA_SPLIT.test: val',
         '[2026-12-07 05:00:01,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.FOV_POINTS_ONLY: %s' % fov,
         '[2026-12-07 05:00:01,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: %s' % filt,
         '[2026-12-07 14:00:00,000  eval_utils.py 99  INFO]  *************** Performance of EPOCH %d *****************' % epoch]
    L += _block('Car AP_R40@0.70, 0.70, 0.70:', *inrun) + _block('Pedestrian AP_R40@0.50, 0.50, 0.50:', *ped)
    L += ['wandb: Run data is saved locally in /storage/wandb/run-20261207_150000-%s' % RUN2,
          '[2026-12-07 15:00:00,000  test.py 141  INFO]  cfg_file         %s' % scfg,
          '[2026-12-07 15:00:00,000  test.py 141  INFO]  ckpt             /home/koyama/data/wandb/run-20261207_050000-%s/files/'
          'ckpt/checkpoint_epoch_152.pth' % run_ckpt,
          '[2026-12-07 15:00:00,000  test.py 141  INFO]  eval_tag         %s' % tag,
          '[2026-12-07 15:10:00,000  eval_utils.py 99  INFO]  *************** Performance of EPOCH 152 *****************']
    L += _block('Car AP_R40@0.70, 0.70, 0.70:', *r2) + _block('Pedestrian AP_R40@0.50, 0.50, 0.50:', *ped)
    return L


def test_synthetic_row_against_synthetic_oracle():
    out = m.read(log(), log(row='O', job='38484', inrun=(80.0, 70.0), r2=(79.0, 69.0)), 'P', '40001', '38484')
    assert 'problem' not in out
    assert out['row_value']['car'] == pytest.approx((70.5, 60.5))
    assert out['oracle_value']['car'] == pytest.approx((79.5, 69.5))
    assert out['o_minus_row'] == pytest.approx((9.0, 9.0))
    assert out['row_value']['scorings'][0]['wandb'] == RUN1 and out['row_value']['scorings'][1]['wandb'] == RUN2
    assert 'O - P: +9.00 BEV / +9.00 3D' in m.report(out)


@pytest.mark.parametrize('bad, want', [
    (dict(cfg=m.CFGS['L']), 'training log'),                       # trained on L's config
    (dict(scfg=m.CFGS['O']), 'ran on'),                            # re-scored with another config
    (dict(run_ckpt='zzzz9999'), 'ran on'),                         # re-scored another run's checkpoint
    (dict(epoch=151), 'no in-run epoch-152'),                      # in-run block of another epoch only
    (dict(tag='i98_K_P_x4_s666_49999_r2'), 'missing'),             # re-scoring tagged with another job
    (dict(dataset='NuScenesDataset'), 'not cropped KITTI val'),
    (dict(fov='False'), 'not cropped KITTI val'),
    (dict(filt='False'), 'not cropped KITTI val'),
])
def test_wrong_logs_give_a_problem(bad, want):
    out = m.read(log(**bad), log(row='O', job='38484'), 'P', '40001', '38484')
    assert 'problem' in out and want in out['problem'], (bad, out.get('problem'))
    assert 'PROBLEM' in m.report(out)


def test_unknown_row_raises():
    with pytest.raises(ValueError):
        m.read(log(), log(row='O', job='38484'), 'C2', '40001', '38484')


def test_real_oracle_38484_reproduces_its_gate():
    if not list((m.TOOLS / 'logs').glob('error_38484_*.txt')):
        pytest.skip('38484 log not present')
    lines = m.log_lines('38484')
    v = m.value(m.parse(lines), 'O', '38484')
    assert 'problem' not in v, v
    assert [s['name'] for s in v['scorings']] == ['in-run', 'r2']
    assert v['scorings'][0]['car'] == pytest.approx((79.4670, 69.5582))
    assert v['scorings'][1]['car'] == pytest.approx((79.6982, 69.7031))
    assert v['scorings'][0]['wandb'] == 'sl6f41ix' and v['scorings'][1]['wandb'] == 'bnbor1k6'
    assert round(v['car'][0], 2) == 79.58 and round(v['car'][1], 2) == 69.63
    # The oracle's log read as row P must fail (another config, another tag).
    assert 'problem' in m.value(m.parse(lines), 'P', '38484')
