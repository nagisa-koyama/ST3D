"""Item 143 (experiments_md T05 §5 item 143): the reader of the accumulation detector's stored-against-target BN statistics.
Its procedure checks (item 119's plus epoch, split, frame count and target view), the ratios and words, the AP parse and
the outputs, on made-up bn_gap.json files and logs."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item143_acc_bn_distance as R  # noqa: E402

NAMES = ([f'backbone_3d.l{i}' for i in range(21)] + [f'backbone_2d.l{i}' for i in range(7)]
         + [f'dense_head.l{i}' for i in range(6)])
H = '[2026-12-21 12:00:00,000  adabn_eval.py 107  INFO]  '
C = '[2026-12-21 12:00:00,000  config.py 13  INFO]  '


def gap_json(ms, lv, n=34, frames=1000):
    return dict(per_layer={nm: dict(mean_shift=ms, log_sd_ratio=lv, max_abs_log_sd_ratio=2 * lv, frac_sd_collapse=0.0,
                                     channels=16) for nm in NAMES[:n]}, summary={}, frames=frames)


def log_text(run_dir, epoch, dataset, split, frames=1000, fov='False', rng=R.RANGE, lidar=None, tar=True, ap=None):
    blk = 'DATA_CONFIG_TAR' if tar else 'DATA_CONFIG'
    lines = [H + f'ckpt             /home/koyama/data/wandb/{run_dir}/files/ckpt/checkpoint_epoch_{epoch}.pth',
             H + 'stats            target', H + 'mix              1.0', H + 'layers           None',
             C + f'cfg.{blk}.SHIFT_COOR: [0.0, 0.0, 1.7]', C + f'cfg.{blk}.POINT_CLOUD_RANGE: {rng}',
             C + f'cfg.{blk}.FOV_POINTS_ONLY: {fov}']
    if lidar is not None:
        lines.append(C + f'cfg.{blk}.LIDAR_DEVICE: {lidar}')
    lines.append(f'[2026-12-21 12:00:01,000  adabn_utils.py 61  INFO]  [adabn] statistics from {frames} of {split} train '
                 f'frames of {dataset} (stride 3), eval-mode view, no labels')
    if ap is not None:
        lines += ['Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:1.0, 2.0, 3.0', f'bev  AP:{ap + 1:.4f}, {ap:.4f}, {ap - 1:.4f}',
                  '3d   AP:0.1, 0.2, 0.3']
    return '\n'.join(lines) + '\n'


def run_dir(job):
    return f'run-20261221_120000-j{job:07d}'


def make(tmp, rows, gaps=None, logs=None):
    """bn_gap.json + log_adabn per row under tmp/out; error_<job>_x.txt per job under tmp/logs."""
    out, lg = tmp / 'out', tmp / 'logs'
    lg.mkdir(parents=True, exist_ok=True)
    gaps, logs = gaps or {}, logs or {}
    for (pair, det, seed, job, tag, epoch) in rows:
        d = out / 'grp' / 'cfg' / tag / 'eval' / f'epoch_{epoch}' / tag
        d.mkdir(parents=True)
        json.dump(gaps.get(tag, gap_json(0.1, 0.1)), open(d / 'bn_gap.json', 'w'))
        p = R.PAIRS[pair]
        (d / 'log_adabn_20261221-120000.txt').write_text(logs.get(tag, log_text(
            run_dir(job), epoch, p['dataset'], p['split'], lidar=p.get('LIDAR_DEVICE'), ap=50.0)))
        (lg / f'error_{job}_x.txt').write_text(f'wandb: Run data is saved locally in /storage/wandb/{run_dir(job)}\n')
    return ['--out', str(tmp / 'res'), '--root', str(out), '--logs', str(lg)]


ROWS = [('NK', 'S', 666, 1, 'tS666', 20), ('NK', 'S', 667, 2, 'tS667', 20),
        ('NK', 'ACC', 666, 3, 'tA666', 20), ('NK', 'ACC', 667, 4, 'tA667', 20),
        ('NK', 'O', 666, 5, 'tO666', 152), ('NK', 'O', 667, 6, 'tO667', 152),
        ('PF', 'S', 666, 7, 'pS666', 115), ('PF', 'S', 667, 8, 'pS667', 115),
        ('PF', 'ACC', 666, 9, 'pA666', 115), ('PF', 'ACC', 667, 10, 'pA667', 115)]


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.setattr(R, 'ROWS', ROWS)
    return ROWS


def test_words_of_the_pair():
    assert R.word_s({666: (0.5, 0.8), 667: (0.7, 0.79)}) == 'closer'
    assert R.word_s({666: (0.5, 0.81), 667: (0.7, 0.79)}) == 'partly'
    assert R.word_s({666: (0.95, 1.0), 667: (1.2, 1.1)}) == 'not closer'
    assert R.word_s({666: (1.25, 1.3), 667: (1.5, 1.26)}) == 'not closer (further)'
    assert R.word_s({666: (0.5, 0.5)}) == 'not read'
    assert R.word_o({666: (2.0, 3.0), 667: (2.5, 9.0)}) == 'further than the oracle'
    assert R.word_o({666: (1.0, 1.25), 667: (0.9, 1.1)}) == 'at the oracle'
    assert R.word_o({666: (1.9, 3.0), 667: (2.5, 9.0)}) == 'between'


def test_view_fields_prefer_the_target_block():
    t = (C + 'cfg.DATA_CONFIG.FOV_POINTS_ONLY: True\n' + C + 'cfg.DATA_CONFIG_TAR.FOV_POINTS_ONLY: False\n'
         + C + 'cfg.DATA_CONFIG.POINT_CLOUD_RANGE: [1]\n')
    v = R.view_fields(t)
    assert v['FOV_POINTS_ONLY'] == 'False' and v['POINT_CLOUD_RANGE'] == '[1]' and v['LIDAR_DEVICE'] is None


def test_car_bev_ap_takes_the_middle_column():
    assert R.car_bev_ap(log_text('r', 20, 'KittiDataset', 3712, ap=65.263)) == pytest.approx(65.263)
    assert R.car_bev_ap(log_text('r', 20, 'KittiDataset', 3712)) is None


def test_readings_end_to_end(tmp_path, rows):
    gaps = {'tS666': gap_json(0.20, 0.20), 'tS667': gap_json(0.20, 0.25), 'tA666': gap_json(0.10, 0.12),
            'tA667': gap_json(0.12, 0.15), 'tO666': gap_json(0.01, 0.01), 'tO667': gap_json(0.01, 0.01),
            'pS666': gap_json(0.10, 0.10), 'pS667': gap_json(0.10, 0.10), 'pA666': gap_json(0.10, 0.08),
            'pA667': gap_json(0.12, 0.10)}
    args = make(tmp_path, rows, gaps=gaps)
    assert R.main(args) == 0  # every declared row passes; N->W and P_f's oracle are not declared in this made-up set
    rd = json.load(open(tmp_path / 'res' / 'item143_readings.json'))
    assert rd['N->K']['all']['word'] == 'closer'
    assert rd['N->K']['all']['r']['666'] == pytest.approx([0.5, 0.6])
    assert rd['N->K']['all']['oracle_word'] == 'further than the oracle'
    assert rd['N->K']['backbone_2d']['word'] == 'closer'
    assert rd['P_s->P_f']['all']['word'] == 'partly'
    assert rd['P_s->P_f']['all']['oracle_word'] == 'not read'
    assert rd['N->W']['all']['word'] == 'not read'
    with open(tmp_path / 'res' / 'item143_per_layer.csv') as f:
        assert len(list(csv.DictReader(f))) == 10 * 34
    assert json.load(open(tmp_path / 'res' / 'item143_problems.json')) == {}
    s = json.load(open(tmp_path / 'res' / 'item143_summary.json'))
    assert s['N->K|S|666']['ap_adabn'] == pytest.approx(50.0)
    assert len(open(tmp_path / 'res' / 'item143_bn_gap_paths.txt').read().splitlines()) == 10


@pytest.mark.parametrize('bad, expect', [
    (dict(epoch=21), 'not epoch 20'),
    (dict(split=7481), 'statistics split of 7481'),
    (dict(frames=500), 'expected 1000'),
    (dict(fov='True'), 'FOV_POINTS_ONLY True'),
    (dict(rng='[-51.2, -51.2, -5, 51.2, 51.2, 3]'), 'POINT_CLOUD_RANGE'),
])
def test_a_failed_check_drops_the_row(tmp_path, rows, bad, expect):
    kw = dict(run_dir=run_dir(3), epoch=20, dataset='KittiDataset', split=3712)
    kw.update(bad)
    args = make(tmp_path, rows, logs={'tA666': log_text(**kw)})
    assert R.main(args) == 1
    pr = json.load(open(tmp_path / 'res' / 'item143_problems.json'))
    assert any(expect in m for m in pr['N->K|ACC|666'])
    assert json.load(open(tmp_path / 'res' / 'item143_readings.json'))['N->K']['all']['word'] == 'not read'


def test_pandarGT_rows_need_lidar_device_1(tmp_path, rows):
    args = make(tmp_path, rows, logs={'pA666': log_text(run_dir(9), 115, 'PandasetDataset', 4880, lidar='0')})
    R.main(args)
    pr = json.load(open(tmp_path / 'res' / 'item143_problems.json'))
    assert any('LIDAR_DEVICE 0' in m for m in pr['P_s->P_f|ACC|666'])


def test_checkpoint_of_another_job_is_refused(tmp_path, rows):
    args = make(tmp_path, rows, logs={'tA667': log_text(run_dir(3), 20, 'KittiDataset', 3712)})
    R.main(args)
    pr = json.load(open(tmp_path / 'res' / 'item143_problems.json'))
    assert any('is not from' in m for m in pr['N->K|ACC|667'])


def test_declared_rows_are_complete():
    keys = {(p, d, s) for p, d, s, *_ in R.ROWS}
    for p in R.PAIRS:
        for d in ('S', 'ACC', 'O'):
            for s in R.SEEDS:
                assert (p, d, s) in keys
    assert len(keys) == len(R.ROWS)


def test_eq_rows_get_the_pair_words(tmp_path, monkeypatch):
    """Analysis 2 (R5): EQ / S with the pair's words on N->K and N->W; EQ / ACC and EQ / STACK beside."""
    rows = [('NK', 'S', 666, 1, 'tS666', 20), ('NK', 'S', 667, 2, 'tS667', 20),
            ('NK', 'ACC', 666, 3, 'tA666', 20), ('NK', 'ACC', 667, 4, 'tA667', 20),
            ('NK', 'EQ', 666, 11, 'tE666', 20), ('NK', 'EQ', 667, 12, 'tE667', 20)]
    monkeypatch.setattr(R, 'ROWS', rows)
    gaps = {'tS666': gap_json(0.20, 0.20), 'tS667': gap_json(0.20, 0.20), 'tA666': gap_json(0.10, 0.10),
            'tA667': gap_json(0.10, 0.10), 'tE666': gap_json(0.19, 0.20), 'tE667': gap_json(0.20, 0.21)}
    assert R.main(make(tmp_path, rows, gaps=gaps)) == 0
    e = json.load(open(tmp_path / 'res' / 'item143_eq_readings.json'))
    assert e['N->K']['word'] == 'not closer' and e['N->W']['word'] == 'not read'
    assert e['N->K']['acc']['666'] == pytest.approx([1.9, 2.0]) and e['N->K']['stack'] == {}


def test_declared_eq_rows():
    eq = {(p, s): (j, t) for p, d, s, j, t, _ in R.ROWS if d == 'EQ'}
    assert eq == {('NK', 666): (41648, 'i143_k_eq_target_s666_41648'), ('NK', 667): (41649, 'i143_k_eq_target_s667_41649'),
                  ('NW', 666): (41648, 'i143_w_eq_target_s666_41648'), ('NW', 667): (41649, 'i143_w_eq_target_s667_41649')}
