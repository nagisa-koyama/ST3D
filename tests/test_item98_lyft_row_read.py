"""Item 98 (experiments_md T05 §5 item 98): the reader of a Lyft row of the x4 IA-SSD grid and its oracle on the target's val
(tools/analysis/item98_lyft_row_read.py). Synthetic logs in the format train.py / test.py write; one test reads the real log of
the Lyft-64 oracle 38490 (gate 64.14 / 45.12) when it is present."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_lyft_row_read as m  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/item98/'
L64_O, L64_C1 = A + 'iassd-x4-oracle-pb-lyft64.yaml', A + 'iassd-x4-global-recount-pb-lyft64.yaml'
L40_O, L40_EV = A + 'iassd-x4-oracle-pb-lyft40.yaml', A + 'iassd-x4-pb-evalonly-on-lyft40.yaml'
L40_P = A + 'iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml'


def _ap(hdr, v):
    return [hdr, 'bbox AP:90.0, 90.0, 90.0', 'bev  AP:%.4f, %.4f, %.4f' % ((v[0],) * 3),
            '3d   AP:%.4f, %.4f, %.4f' % ((v[1],) * 3), 'aos  AP:50.0, 50.0, 50.0']


def _perf(epoch, car, ped):
    return (['[2026-12-07 01:00:00,000  eval_utils.py 106  INFO]  *************** Performance of EPOCH %d *****************'
             % epoch] + _ap('Car AP_R40@0.70, 0.70, 0.70:', car) + _ap('Car AP_R40@0.70, 0.50, 0.50:', (99.0, 99.0))
            + _ap('Pedestrian AP_R40@0.50, 0.50, 0.50:', ped))


def _train(cfg, wid, dataset='LyftDataset', lidar=64, split='val', inrun=None):
    """train.py's head: W&B run line, cfg_file, the DATA_CONFIG_TAR dump, in-run evaluations {epoch: (car, ped)}."""
    L = ['wandb: Run data is saved locally in /storage/wandb/run-20261207_010000-%s' % wid,
         '[2026-12-07 01:00:00,000  train.py 183  INFO]  cfg_file         %s' % cfg,
         '[2026-12-07 01:00:00,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.LIDAR_CONFIG: %s' % lidar,
         '[2026-12-07 01:00:00,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.DATASET: %s' % dataset,
         'cfg.DATA_CONFIG_TAR.DATA_SPLIT = edict()',
         '[2026-12-07 01:00:00,000  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.DATA_SPLIT.test: %s' % split]
    for ep, (car, ped) in sorted((inrun or {}).items()):
        L += _perf(ep, car, ped)
    return L


def _score(wid, cfg, run, tag, car, ped, epoch=30):
    return (['wandb: Run data is saved locally in /home/koyama/code/ST3D/tools/wandb/run-20261207_020000-%s' % wid,
             '[2026-12-07 02:00:00,000  test.py 302  INFO]  cfg_file         %s' % cfg,
             '[2026-12-07 02:00:00,000  test.py 302  INFO]  ckpt             /home/koyama/data/wandb/run-20261207_010000-%s/'
             'files/ckpt/checkpoint_epoch_%d.pth' % (run, epoch),
             '[2026-12-07 02:00:00,000  test.py 302  INFO]  eval_tag         %s' % tag] + _perf(30, car, ped))


def _l64_logs(c1_inrun=(50.0, 30.0), c1_r2=(51.0, 31.0), o_inrun=(64.0, 45.0), o_r2=(64.2, 45.2)):
    row = _train(L64_C1, 'cccc0001', inrun={29: ((40.0, 20.0), (1.0, 1.0)), 30: (c1_inrun, (20.0, 10.0))}) + \
        _score('cccc0002', L64_C1, 'cccc0001', 'i98_L64_C1_x4_s666_50001_r2', c1_r2, (22.0, 12.0))
    o = _train(L64_O, 'oooo0001', inrun={29: ((60.0, 40.0), (1.0, 1.0)), 30: (o_inrun, (30.0, 20.0))}) + \
        _score('oooo0002', L64_O, 'oooo0001', 'i98_L64_O_x4_s666_38490_r2', o_r2, (32.0, 22.0))
    return row, o


def test_l64_in_run_epoch_30_plus_rescoring():
    row, o = _l64_logs()
    out = m.read(row, o, 'L64', 'C1', '50001', '38490')
    assert 'problem' not in out, out
    assert out['row_value']['car'] == (50.5, 30.5) and out['oracle_value']['car'] == (64.1, 45.1)   # epoch 30, not 29
    assert out['row_value']['ped'] == (21.0, 11.0) and abs(out['row_value']['spread'] - 1.0) < 1e-9
    assert abs(out['o_minus_row'][0] - 13.6) < 1e-9 and abs(out['o_minus_row'][1] - 14.6) < 1e-9
    assert [s['wandb'] for s in out['row_value']['scorings']] == ['cccc0001', 'cccc0002']
    assert 'O - C1: +13.60 BEV / +14.60 3D' in m.report(out)


def test_in_run_value_never_taken_from_the_rescoring():
    # no in-run epoch-30 block in the training part: the re-scoring's own "Performance of EPOCH 30" must not stand in
    row = _train(L64_C1, 'cccc0001', inrun={29: ((40.0, 20.0), (1.0, 1.0))}) + \
        _score('cccc0002', L64_C1, 'cccc0001', 'i98_L64_C1_x4_s666_50001_r2', (51.0, 31.0), (22.0, 12.0))
    out = m.read(row, _l64_logs()[1], 'L64', 'C1', '50001', '38490')
    assert 'no in-run epoch-30' in out['problem']


def test_l40_rows_take_two_rescorings_and_ignore_the_nuscenes_in_run():
    row = _train(L40_P, 'pppp0001', dataset='NuScenesDataset', lidar='None', inrun={30: ((20.0, 10.0), (5.0, 5.0))})
    row += _score('pppp0002', L40_EV, 'pppp0001', 'i98_L40_P_x4_s666_50002_r1', (40.0, 20.0), (10.0, 8.0))
    row += _score('pppp0003', L40_EV, 'pppp0001', 'i98_L40_P_x4_s666_50002_r2', (40.4, 20.2), (11.0, 9.0))
    o = _train(L40_O, 'oooo0001', lidar=40, inrun={30: ((75.0, 58.0), (40.0, 30.0))}) + \
        _score('oooo0002', L40_O, 'oooo0001', 'i98_L40_O_x4_s666_38489_r2', (75.4, 58.4), (41.0, 31.0))
    out = m.read(row, o, 'L40', 'P', '50002', '38489')
    assert 'problem' not in out, out
    assert abs(out['row_value']['car'][0] - 40.2) < 1e-9 and abs(out['row_value']['car'][1] - 20.1) < 1e-9
    assert abs(out['oracle_value']['car'][0] - 75.2) < 1e-9
    assert abs(out['o_minus_row'][0] - 35.0) < 1e-9 and abs(out['row_value']['spread'] - 0.4) < 1e-9


def test_problems_are_reported_not_read():
    row, o = _l64_logs()
    assert 'problem' in m.read(row, o, 'L64', 'C1', '50009', '38490')              # another job's tags
    head = _train(L64_C1, 'cccc0001', inrun={29: ((40.0, 20.0), (1.0, 1.0)), 30: ((50.0, 30.0), (20.0, 10.0))})
    assert 'scoring i98_L64_C1_x4_s666_50001_r2 missing' in m.read(head, o, 'L64', 'C1', '50001', '38490')['problem']
    # the oracle trained with an in-run evaluation that is not Lyft-64 val
    bad_o = _train(L64_O, 'oooo0001', lidar=40, inrun={30: ((64.0, 45.0), (1.0, 1.0))}) + \
        _score('oooo0002', L64_O, 'oooo0001', 'i98_L64_O_x4_s666_38490_r2', (64.2, 45.2), (32.0, 22.0))
    assert 'not Lyft-64 val' in m.read(row, bad_o, 'L64', 'C1', '50001', '38490')['problem']
    # a re-scoring on another config, on another run's checkpoint, or on another epoch
    for cfg, run, ep in ((L64_O, 'cccc0001', 30), (L64_C1, 'zzzz0001', 30), (L64_C1, 'cccc0001', 29)):
        r = _train(L64_C1, 'cccc0001', inrun={30: ((50.0, 30.0), (20.0, 10.0))}) + \
            _score('cccc0002', cfg, run, 'i98_L64_C1_x4_s666_50001_r2', (51.0, 31.0), (22.0, 12.0), epoch=ep)
        assert 'scoring i98_L64_C1_x4_s666_50001_r2 ran on' in m.read(r, o, 'L64', 'C1', '50001', '38490')['problem']
    assert 'PROBLEM' in m.report(m.read(row, o, 'L64', 'C1', '50009', '38490'))
    with pytest.raises(ValueError):
        m.plan('L64', 'P')                                                          # Lyft-64 has no lattice row


def test_real_lyft64_oracle_log_reproduces_its_gate():
    if not list((m.TOOLS / 'logs').glob('error_38490_*.txt')):
        pytest.skip('log of 38490 not present')
    lines = m.log_lines('38490')
    how, cfg, scfg = m.plan('L64', 'C1')[1]
    v = m.value(m.parse(lines), 'L64', 'O', '38490', how, cfg, scfg)
    assert 'problem' not in v, v
    assert round(v['car'][0], 2) == 64.14 and round(v['car'][1], 2) == 45.12     # T05 item 98, gate of 38490
