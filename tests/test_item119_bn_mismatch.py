"""Item 119 (experiments_md T05 §5 item 119): the reader of stored-against-target BN statistics. Its procedure checks
(layer count, statistics mode, mix, layer filter, checkpoint of the declared job, target dataset, frame count), the
summaries, the P-against-L words, and the outputs, on made-up bn_gap.json files."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item119_bn_mismatch as R  # noqa: E402

NAMES = ([f'backbone_3d.l{i}' for i in range(21)] + [f'backbone_2d.l{i}' for i in range(7)]
         + [f'dense_head.l{i}' for i in range(6)])
assert len(NAMES) == 34


def gap_json(ms, lv, n=34, frames=1000):
    names = NAMES[:n]
    return dict(per_layer={nm: dict(mean_shift=ms, log_sd_ratio=lv, max_abs_log_sd_ratio=2 * lv, frac_sd_collapse=0.0,
                                     channels=16) for nm in names}, summary={}, frames=frames)


def log_text(run_dir, stats='target', mix='1.0', layers='None', dataset='KittiDataset', frames=1000):
    h = '[2026-11-09 01:06:03,312  adabn_eval.py 107  INFO]  '
    return '\n'.join([
        h + f'ckpt             /home/koyama/data/wandb/{run_dir}/files/ckpt/checkpoint_epoch_152.pth',
        h + f'stats            {stats}', h + 'stats_frames     1000', h + f'mix              {mix}',
        h + f'layers           {layers}',
        f'[2026-11-09 01:06:04,150  adabn_utils.py 61  INFO]  [adabn] statistics from {frames} of 3712 train frames of '
        f'{dataset} (stride 3), eval-mode view, no labels'])


def make(tmp, rows, gaps=None, logs=None, run_dirs=None, skip_log=()):
    """Write bn_gap.json + log_adabn_*.txt per row under tmp/out, and error_<job>_x.txt per job under tmp/logs."""
    out, lg = tmp / 'out', tmp / 'logs'
    lg.mkdir(parents=True, exist_ok=True)
    gaps, logs, run_dirs = gaps or {}, logs or {}, run_dirs or {}
    for (t, det, seed, job, prefix) in rows:
        tag = R.tag_of(t, det, seed, job, prefix)
        d = out / 'cfgdir' / 'cfg' / tag / 'eval' / 'epoch_152' / tag
        d.mkdir(parents=True)
        json.dump(gaps.get(job, gap_json(0.1, 0.05)), open(d / 'bn_gap.json', 'w'))
        rd = f'run-20261108_020021-{job:08d}'[:28]
        own = run_dirs.get(job, rd)
        if job not in skip_log:
            (d / 'log_adabn_20261109-010600.txt').write_text(
                logs.get(job, log_text(own, dataset=R.TARGETS[t][1])))
        (lg / f'error_{job}_x.txt').write_text(f'wandb: Run data is saved locally in /storage/wandb/{rd}\n')
    return ['--out', str(tmp / 'res'), '--root', str(out), '--logs', str(lg)]


K_ROWS = [('K', 'O', 666, 1, 'i42a'), ('K', 'P', 666, 2, 'i42a'), ('K', 'L', 666, 3, 'i42a'), ('K', 'C1', 666, 4, 'i42a'),
          ('K', 'P', 667, 5, 'i42a'), ('K', 'L', 667, 6, 'i42a')]


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.setattr(R, 'ROWS', K_ROWS)
    return K_ROWS


def test_rows_cover_the_declared_jobs():
    keys = {(t, d, s) for t, d, s, _, _ in R.ROWS}
    assert len(keys) == len(R.ROWS) == 36
    for t in 'KWPL':
        for d in ('O', 'P', 'L', 'C1'):
            assert (t, d, 666) in keys and (t, d, 667) in keys
    assert {(d, s) for t, d, s in keys if t == 'K' and s == 668} == {('O', 668), ('P', 668), ('L', 668), ('C1', 668)}
    assert R.tag_of('K', 'P', 666, 32283, 'i42a') == 'i42a_K_P_s666_32283'


def test_pass_summaries_and_outputs(tmp_path, rows):
    gaps = {1: gap_json(0.1, 0.05), 2: gap_json(0.9, 0.4), 3: gap_json(0.3, 0.2), 4: gap_json(0.5, 0.3),
            5: gap_json(0.8, 0.5), 6: gap_json(0.2, 0.1)}
    assert R.main(make(tmp_path, rows, gaps=gaps)) == 0
    s = json.load(open(tmp_path / 'res' / 'item119_summary.json'))
    assert s['KITTI|P|666']['M'] == pytest.approx(0.9) and s['KITTI|P|666']['V'] == pytest.approx(0.4)
    assert s['KITTI|O|666']['M_backbone_2d'] == pytest.approx(0.1)
    assert s['KITTI|L|666']['frames'] == 1000
    with open(tmp_path / 'res' / 'item119_KITTI_s666_34x3.csv') as f:
        r = list(csv.reader(f))
    assert r[0] == ['layer_index', 'layer', 'channels', 'mean_shift_O', 'log_sd_ratio_O', 'mean_shift_P',
                    'log_sd_ratio_P', 'mean_shift_L', 'log_sd_ratio_L', 'mean_shift_C1', 'log_sd_ratio_C1']
    assert len(r) == 35 and r[1][1] == NAMES[0]
    with open(tmp_path / 'res' / 'item119_per_layer.csv') as f:
        assert len(list(csv.reader(f))) == 1 + 34 * 6
    text = (tmp_path / 'res' / 'item119_read.txt').read_text()
    assert 'KITTI: P against L' in text and 'P further from the target than L at every seed' in text
    assert 'NOT READ' not in text


@pytest.mark.parametrize('job,kw,needle', [
    (2, dict(stats='source'), 'stats source'),
    (2, dict(mix='0.5'), 'mix 0.5'),
    (2, dict(layers='^backbone'), 'layer filter'),
    (2, dict(dataset='WaymoDataset'), 'statistics from WaymoDataset'),
    (2, dict(frames=500), 'frames 1000 in bn_gap.json, 500 in the log'),
])
def test_each_log_check_fails(tmp_path, rows, job, kw, needle):
    rd = f'run-20261108_020021-{job:08d}'[:28]
    args = make(tmp_path, rows, logs={job: log_text(rd, **kw)})
    assert R.main(args) == 1
    p = json.load(open(tmp_path / 'res' / 'item119_problems.json'))
    assert list(p) == ['KITTI|P|666'] and any(needle in x for x in p['KITTI|P|666'])


def test_wrong_checkpoint_layer_count_missing_log_and_duplicates(tmp_path, rows):
    args = make(tmp_path, rows, run_dirs={2: 'run-20261108_020021-otherrun'}, gaps={3: gap_json(0.1, 0.1, n=33)},
                skip_log=(4,))
    tag = R.tag_of('K', 'P', 667, 5, 'i42a')
    dup = tmp_path / 'out' / 'other' / tag / 'eval' / 'epoch_1' / tag
    dup.mkdir(parents=True)
    json.dump(gap_json(0.1, 0.1), open(dup / 'bn_gap.json', 'w'))
    assert R.main(args) == 1
    p = json.load(open(tmp_path / 'res' / 'item119_problems.json'))
    assert any('is not from' in x for x in p['KITTI|P|666'])
    assert any('33 BN layers' in x for x in p['KITTI|L|666'])
    assert any('no log_adabn' in x for x in p['KITTI|C1|666'])
    assert any('2 bn_gap.json files' in x for x in p['KITTI|P|667'])
    s = json.load(open(tmp_path / 'res' / 'item119_summary.json'))
    assert set(s) == {'KITTI|O|666', 'KITTI|L|667'}


def test_words():
    a = dict(M=1.0, V=1.0)
    assert R.compare(a, dict(M=0.5, V=0.5)) == 'P>L'
    assert R.compare(a, dict(M=2.0, V=2.0)) == 'L>P'
    assert R.compare(a, dict(M=0.5, V=2.0)) == 'mixed'
    hi, lo = dict(M=1.0, V=1.0), dict(M=0.1, V=0.1)
    summ = {('K', 'P', 666): hi, ('K', 'L', 666): lo, ('K', 'P', 667): hi, ('K', 'L', 667): lo,
            ('W', 'P', 666): hi, ('W', 'L', 666): lo, ('W', 'P', 667): lo, ('W', 'L', 667): hi,
            ('P', 'P', 666): lo, ('P', 'L', 666): hi, ('P', 'P', 667): lo, ('P', 'L', 667): hi}
    o = R.orders(summ)
    assert o['K']['word'] == 'P further from the target than L at every seed'
    assert o['W']['word'] == 'not the same at every seed'
    assert o['P']['word'] == 'L further from the target than P at every seed'
    assert o['L']['word'] == 'not read'


def test_parse_real_log_header():
    f = R.parse_adabn_log(log_text('run-20261108_020021-0i5ai4hn'))
    assert f['stats'] == 'target' and f['mix'] == '1.0' and f['layers'] == 'None'
    assert f['ckpt'].endswith('run-20261108_020021-0i5ai4hn/files/ckpt/checkpoint_epoch_152.pth')
    assert (f['frames'], f['split_frames'], f['dataset']) == (1000, 3712, 'KittiDataset')
