"""Item 131 D2 (experiments_md T05 item 131): checkpoint plan, Car R40 block parsing, summary, collect."""
import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), '..', 'tools', 'analysis', 'item131_d2_epochs.py')
_spec = importlib.util.spec_from_file_location('item131_d2_epochs', _PATH)
d2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d2)


def _block(bev, d3, bev05=(70.0, 69.0, 72.0), d305=(69.0, 68.0, 70.0), ap_bev=(1.0, 2.0, 3.0)):
    f = lambda t: '%.4f, %.4f, %.4f' % t
    return '\n'.join([
        '[x eval_utils.py 189 INFO]  Car AP@0.70, 0.70, 0.70:',
        'bbox AP:1.0, 1.0, 1.0', 'bev  AP:' + f(ap_bev), '3d   AP:1.0, 1.0, 1.0', 'aos  AP:1.0, 1.0, 1.0',
        'Car AP_R40@0.70, 0.70, 0.70:',
        'bbox AP:66.0, 62.0, 65.0', 'bev  AP:' + f(bev), '3d   AP:' + f(d3), 'aos  AP:65.96, 61.92, 64.63',
        'Car AP@0.70, 0.50, 0.50:',
        'bbox AP:1.0, 1.0, 1.0', 'bev  AP:9.0, 9.0, 9.0', '3d   AP:9.0, 9.0, 9.0', 'aos  AP:1.0, 1.0, 1.0',
        'Car AP_R40@0.70, 0.50, 0.50:',
        'bbox AP:66.0, 62.0, 65.0', 'bev  AP:' + f(bev05), '3d   AP:' + f(d305), 'aos  AP:65.96, 61.92, 64.63',
        'Pedestrian AP@0.50, 0.50, 0.50:', 'bbox AP:32.8557, 33.1094, 32.5878',
    ])


def _load(path):
    return '[x detector3d_template.py 385 INFO]  ==> Loading parameters from checkpoint %s to GPU' % path


def _mk_run(base, rid, epochs):
    d = os.path.join(base, 'run-20261213_000000-%s' % rid, 'files', 'ckpt')
    os.makedirs(d)
    for e in epochs:
        open(os.path.join(d, 'checkpoint_epoch_%d.pth' % e), 'w').close()
    return d


def test_plan_later_run_overrides_and_missing_raises(tmp_path):
    a = _mk_run(str(tmp_path), 'aaaa', [1, 2, 3])
    b = _mk_run(str(tmp_path), 'bbbb', [3, 4])
    plan = d2.ckpt_plan(['aaaa', 'bbbb'], [1, 2, 3, 4], base=str(tmp_path))
    assert [e for e, _ in plan] == [1, 2, 3, 4]
    assert plan[2][1] == os.path.join(b, 'checkpoint_epoch_3.pth')
    assert plan[0][1] == os.path.join(a, 'checkpoint_epoch_1.pth')
    with pytest.raises(FileNotFoundError):
        d2.ckpt_plan(['aaaa'], [1, 2, 3, 4], base=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        d2.ckpt_plan(['cccc'], [1], base=str(tmp_path))


def test_parse_reads_r40_moderate_and_pairs_with_latest_load():
    text = '\n'.join([
        _load('/storage/wandb/run-x-start/files/ckpt/checkpoint_epoch_20.pth'),   # pretrained init
        'training ...',
        _load('/storage/wandb/run-x-r/files/ckpt/checkpoint_epoch_29.pth'),
        _block((60.1, 58.2, 59.3), (33.1, 32.7, 34.1)),
        _load('/storage/wandb/run-x-r/files/ckpt/checkpoint_epoch_30.pth'),
        _block((61.0, 59.5, 60.0), (34.0, 33.0, 35.0), bev05=(70.0, 68.9, 72.1)),
    ])
    got = d2.parse_scored(text)
    assert [ck for ck, _ in got] == [29, 30]
    assert got[0][1]['bev'] == (60.1, 58.2, 59.3)     # R40, not the AP@ (11-point) block
    assert got[1][1]['3d'][1] == 33.0
    assert got[1][1]['bev05'][1] == 68.9


def test_parse_incomplete_block_raises():
    text = 'Car AP_R40@0.70, 0.70, 0.70:\nbbox AP:1.0, 1.0, 1.0\nbev  AP:1.0, 2.0, 3.0\n'
    with pytest.raises(ValueError):
        d2.parse_scored(text)


def test_summary_best_earliest_on_tie_and_minus_final():
    rows = [(1, 60.0, 20.0), (2, 63.0, 25.0), (3, 63.0, 22.0), (4, 58.0, 26.0), (5, 57.0, 21.0),
            (6, 59.0, 23.0)]
    s = d2.summarize(rows)
    assert s['best_bev_epoch'] == 2 and s['best_bev'] == 63.0
    assert s['best_bev_minus_final'] == pytest.approx(4.0)
    assert s['best_3d_epoch'] == 4 and s['best_3d_minus_final'] == pytest.approx(3.0)
    assert s['final_epoch'] == 6
    assert s['last5_bev_range'] == pytest.approx(6.0)


def test_collect_flags_wrong_checkpoint_traceback_and_compares_inrun(tmp_path):
    logdir = tmp_path / 'd2'
    logdir.mkdir()
    plan = [(1, '/x/checkpoint_epoch_1.pth'), (2, '/x/checkpoint_epoch_2.pth'), (3, '/x/checkpoint_epoch_3.pth')]
    (logdir / 'e01.log').write_text('\n'.join([
        'wandb: View run at https://wandb.ai/nagisa/st3d/runs/abc123', _load('/x/checkpoint_epoch_1.pth'),
        _block((50.0, 49.0, 48.0), (20.0, 19.0, 18.0))]))
    (logdir / 'e02.log').write_text('\n'.join([_load('/x/checkpoint_epoch_7.pth'),        # wrong checkpoint
                                               _block((50.0, 49.0, 48.0), (20.0, 19.0, 18.0))]))
    (logdir / 'e03.log').write_text('\n'.join([_load('/x/checkpoint_epoch_3.pth'),
                                               _block((51.0, 50.5, 48.0), (21.0, 20.0, 18.0)),
                                               'Traceback (most recent call last):']))
    inrun = tmp_path / 'train.log'
    inrun.write_text('\n'.join([_load('/s/checkpoint_epoch_3.pth'),
                                _block((51.0, 50.47, 48.0), (21.0, 20.01, 18.0))]))
    lines, problems, summary, comps = d2.collect(str(logdir), plan, [str(inrun)])
    assert len(lines) == 3                      # header, epoch 1, epoch 3
    assert lines[1].split('\t')[0] == '1' and lines[1].split('\t')[-1] == 'abc123'
    assert any('epoch 2' in p and 'checkpoint epoch 7' in p for p in problems)
    assert any('epoch 3' in p and 'Traceback' in p for p in problems)
    assert summary['final_epoch'] == 3 and summary['best_bev_epoch'] == 3
    assert comps == [(3, 'train.log', 50.47, 50.5, 20.01, 20.0)]
