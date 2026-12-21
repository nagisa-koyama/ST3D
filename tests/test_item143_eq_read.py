"""Item 143 analysis 2 (experiments_md T05 §5 item 143): the reader of EQ's readings R1-R4, on made-up logs."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item143_eq_read as E  # noqa: E402

H = '[2026-12-22 12:00:00,000  adabn_eval.py 107  INFO]  '


def log(run, stats, ap, epoch=20):
    return '\n'.join([H + f'ckpt             /home/koyama/data/wandb/{run}/files/ckpt/checkpoint_epoch_{epoch}.pth',
                      H + f'stats            {stats}', H + 'mix              1.0', H + 'layers           None',
                      'Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:1.0, 2.0, 3.0',
                      f'bev  AP:{ap + 1:.4f}, {ap:.4f}, {ap - 1:.4f}', '3d   AP:0.1, 0.2, 0.3']) + '\n'


def make(tmp, aps, check=None, inrun=None, epoch=20):
    out, lg = tmp / 'out', tmp / 'logs'
    lg.mkdir(parents=True)
    jobs = {666: 101, 667: 102}
    for s, j in jobs.items():
        (lg / f'error_{j}_x.txt').write_text(f'wandb: Run data is saved locally in /storage/wandb/run-1_1-r{j}\n'
                                             + ('' if inrun is None or s != 666 else log('x', 'none', inrun)))
    for (t, stats, s), ap in aps.items():
        tag = E.TAGS[t].format(stats=stats, seed=s, job=jobs[s])
        d = out / 'g' / tag / 'eval' / 'epoch_20' / tag
        d.mkdir(parents=True)
        (d / 'log_adabn_1.txt').write_text(log(f'run-1_1-r{jobs[s]}', stats, ap, epoch))
    if check is not None:
        tag = E.CHECK_TAG.format(job=101)
        d = out / 'g' / tag / 'eval' / 'epoch_20' / tag
        d.mkdir(parents=True)
        (d / 'log_adabn_1.txt').write_text(log('run-1_1-r101', 'none', check))
    return ['101', '102', '--out', str(tmp / 'res'), '--root', str(out), '--logs', str(lg)]


def full(k_none=(73.0, 72.0), k_tgt=(70.0, 70.0), w_none=(49.0, 49.0), w_tgt=(50.0, 50.0)):
    v = {}
    for (t, st), pair in {('kitti', 'none'): k_none, ('kitti', 'target'): k_tgt, ('waymo', 'none'): w_none,
                          ('waymo', 'target'): w_tgt}.items():
        v[(t, st, 666)], v[(t, st, 667)] = pair
    return v


def test_word():
    assert E.word({666: 1.9, 667: -1.9}) == 'level'
    assert E.word({666: -2.0, 667: -3.0}) == 'below'
    assert E.word({666: 2.5, 667: 2.0}) == 'above'
    assert E.word({666: -5.0, 667: -1.0}) == 'unresolved'
    assert E.word({666: 1.0}) == 'not read'


def test_end_to_end(tmp_path):
    args = make(tmp_path, full(k_none=(60.0, 61.0), w_none=(47.0, 48.0)), check=49.0, inrun=49.03)
    assert E.main(args) == 0
    r = json.load(open(tmp_path / 'res' / 'eq_read.json'))
    assert r['check']['passed']
    k, w = r['readings']['kitti'], r['readings']['waymo']
    assert k['R1']['word'] == 'count needed' and k['R1']['d']['666'] == pytest.approx(60.0 - 73.1383)
    assert k['R2']['word'] == 'count not needed'
    assert k['R3']['word'] == 'reversed'            # 60 - 65.26, 61 - 66.76
    assert w['R1']['word'] == 'count not needed'    # -2.26 / -1.50: |mean| 1.88 < 2 -> level
    assert w['R3']['word'] == 'unresolved'          # +1.70 / +3.31: mean +2.51, but not >= 2 at both seeds


def test_failed_check_reads_nothing(tmp_path):
    args = make(tmp_path, full(), check=49.0, inrun=49.2)   # 0.2 apart
    assert E.main(args) == 1
    r = json.load(open(tmp_path / 'res' / 'eq_read.json'))
    assert not r['check']['passed'] and r['readings'] == {}


def test_wrong_epoch_is_refused(tmp_path):
    args = make(tmp_path, full(), check=49.0, inrun=49.0, epoch=19)
    assert E.main(args) == 1
    pr = json.load(open(tmp_path / 'res' / 'eq_read.json'))['problems']
    assert len(pr) == 8 and all(any('not epoch 20' in m for m in v) for v in pr.values())
