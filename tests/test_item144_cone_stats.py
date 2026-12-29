"""Item 144 (experiments_md T05 §5 item 144): P_s->P_f with the field of view matched. The reader's distances, checks and
words on made-up bn_stats.npz / bn_gap.json / logs / rule-A tables, and adabn_eval's argument guard for --stats source
with --stats_point_crop cone."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item144_cone_stats as R  # noqa: E402

NAMES = ([f'backbone_3d.l{i}' for i in range(21)] + [f'backbone_2d.l{i}' for i in range(7)]
         + [f'dense_head.l{i}' for i in range(6)])
H = '[2026-12-21 21:00:00,000  adabn_eval.py 107  INFO]  '
RUN = {26389: 'run-20260928_054827-u2i837pw', 32124: 'run-20261107_131332-1v4pelr3',
       41381: 'run-20261220_105321-6qoxnqsq', 41382: 'run-20261220_105328-lx9awxr1'}
STORED = (np.zeros(4), np.ones(4))
TGT = (np.full(4, 0.10), np.full(4, 1.21))


def gap_of(a, b):
    return {n: dict(R.layer_gap(a, b), max_abs_log_sd_ratio=0.0, frac_sd_collapse=0.0, channels=4) for n in NAMES}


def log(job, stats, crop='none', mask=False, frames=1000, epoch=115, split=4880):
    lines = [H + f'ckpt             /storage/wandb/{RUN[job]}/files/ckpt/checkpoint_epoch_{epoch}.pth',
             H + f'stats            {stats}', H + 'stats_frames     1000', H + 'mix              1.0',
             H + 'layers           None', H + f'bev_mask         {"cone" if mask else "none"}',
             H + f'stats_point_crop {crop}',
             f'[x] [adabn] statistics from {frames} of {split} train frames of PandasetDataset (stride 4), eval-mode view']
    if crop == 'cone':
        lines.append(f'[x] [adabn] point crop: statistics from the {stats} TRAIN points inside the cone of 60 deg about '
                     'heading 0 deg (POINT_CONE_CROP); evaluation input unchanged')
    if mask:
        lines.append('[x] [adabn] BEV mask: cone of 60 deg about heading 0 deg over POINT_CLOUD_RANGE [...], every '
                     'BatchNorm2d')
    return '\n'.join(lines) + '\n'


def write_run(root, tag, saved, new, text=None, npz=True):
    d = root / 'grp' / 'cfg' / tag / 'eval' / 'epoch_115' / tag
    d.mkdir(parents=True)
    json.dump(dict(per_layer=gap_of(saved, new), summary={}, frames=1000), open(d / 'bn_gap.json', 'w'))
    if npz:
        arr = {}
        for n in NAMES:
            arr[n + '|saved_mean'], arr[n + '|saved_var'] = saved
            arr[n + '|new_mean'], arr[n + '|new_var'] = new
        np.savez(d / 'bn_stats.npz', **arr)
    if text is not None:
        (d / 'log_adabn_20261221-210000.txt').write_text(text)


def make(tmp, cone=None, item143=None, none_rows=None):
    """Every file part 1 and part 2 read. cone: {job: (mu, var)} of the srccone re-estimate."""
    root, logs, out = tmp / 'out', tmp / 'logs', tmp / 'res'
    logs.mkdir(parents=True)
    out.mkdir()
    for job, run in RUN.items():
        (logs / f'error_{job}_x.txt').write_text(f'wandb: Run data is saved locally in /storage/wandb/{run}\n')
    cone = cone or {26389: STORED, 32124: STORED, 41381: (np.full(4, 0.06), np.full(4, 1.1236)),
                    41382: (np.full(4, 0.06), np.full(4, 1.1236))}
    for job in RUN:
        write_run(root, R.tag('srccone', job), STORED, cone[job], log(job, 'source', 'cone'))
        write_run(root, R.tag('srcfull', job), STORED, (np.full(4, 0.01), np.ones(4)), log(job, 'source'))
        write_run(root, R.tag('tgt', job), STORED, TGT, log(job, 'target'))
    for (k, s), t in R.ITEM143_TAGS.items():
        write_run(root, t, STORED, (item143 or {}).get(t, TGT), npz=False)
    for t in R.ORACLE_TAGS.values():
        write_run(root, t, STORED, (np.full(4, 0.02), np.full(4, 1.02)), npz=False)
    write_run(root, R.ITEM45_MASK_TAG, STORED, (np.full(4, 0.08), np.full(4, 1.10)), npz=False)
    for job in (32124, 41381, 41382):
        write_run(root, R.tag('mask', job), STORED, (np.full(4, 0.07), np.full(4, 1.10)), log(job, 'target', mask=True),
                  npz=False)
    none_rows = none_rows or {32124: 69.27, 41381: 80.55, 41382: 81.01}
    car = [f'{"none_%d" % j:48s} 21.00 /  15.00   {v:.2f} /  50.00' for j, v in none_rows.items()]
    car += [f'{"mask_32124":48s} 22.00 /  16.00   73.00 /  55.00', f'{"mask_41381":48s} 22.00 /  16.00   76.00 /  56.00',
            f'{"mask_41382":48s} 22.00 /  16.00   77.00 /  57.00']
    (out / 'protocols_Car_1.txt').write_text('header\n' + '\n'.join(car) + '\n')
    (out / 'protocols_Pedestrian_1.txt').write_text('\n'.join(x.replace('/  50.00', '/  30.00') for x in car) + '\n')
    return ['--out', str(out), '--root', str(root), '--logs', str(logs)]


def test_layer_gap_matches_the_definition():
    g = R.layer_gap((np.zeros(2), np.ones(2)), (np.full(2, 0.5), np.full(2, 4.0)), eps=0.0)
    assert g['mean_shift'] == pytest.approx(0.5) and g['log_sd_ratio'] == pytest.approx(np.log(2.0))


def test_zero_distance_gives_no_word():
    r = R.ratio(dict(M=0.1, V=0.1), dict(M=0.2, V=0.0))
    assert r[0] == pytest.approx(0.5) and np.isnan(r[1])
    assert R.word143({666: r, 667: r}) == 'partly'


def test_words():
    assert R.word143({666: (0.5, 0.7), 667: (0.8, 0.6)}) == 'closer'
    assert R.word143({666: (0.5, 0.97), 667: (0.8, 0.6)}) == 'partly'
    assert R.word143({666: (1.3, 1.25), 667: (1.4, 1.3)}) == 'not closer (further)'
    assert R.word143({666: (0.5, 0.5)}) == 'not read'
    assert R.word99({666: 2.5, 667: 1.6}) == 'above'          # mean 2.05, both positive
    assert R.word99({666: 5.0, 667: -0.5}) == 'within resolution'
    assert R.word99({666: -2.0, 667: -2.0}, 'raises', 'lowers') == 'lowers'


def test_parse_protocols():
    p = Path(__file__).parent / '_tmp_protocols.txt'
    try:
        p.write_text('pf_none_26389                                      21.63 /  15.16   71.98 /  51.90\nx\n')
        assert R.parse_protocols(p) == {'pf_none_26389': (71.98, 51.90)}
    finally:
        p.unlink()


def test_end_to_end(tmp_path):
    assert R.main(make(tmp_path)) == 0
    r = json.load(open(tmp_path / 'res' / 'item144_read.json'))
    p1 = r['part1']['readings']
    assert p1['cone']['word'] == 'closer' and p1['stored']['word'] == 'not closer'
    assert p1['h_over_half'] == []                       # srcfull is near the stored statistics
    p2 = r['part2']['readings']
    assert p2['x_S']['bev'] == {'666': pytest.approx(74.49 - 71.99), '667': pytest.approx(73.0 - 69.27)}
    assert p2['x_S']['word'] == 'raises'
    assert p2['x_ACC']['word'] == 'lowers'               # 76 - 80.55, 77 - 81.01
    assert p2['y']['bev'] == {'666': pytest.approx(80.55 - 74.49), '667': pytest.approx(81.01 - 73.0)}
    assert p2['y']['word'] == 'above'


def test_c1_item143_not_reproduced(tmp_path):
    args = make(tmp_path, item143={'i141_s2f_plain_41382': (np.full(4, 0.11), np.full(4, 1.21))})
    assert R.main(args) == 1
    pr = json.load(open(tmp_path / 'res' / 'item144_read.json'))['part1']['problems']
    assert list(pr) == ['ACC_667'] and pr['ACC_667'][0].startswith('c1:')


def test_c3_wrong_arm_log(tmp_path):
    args = make(tmp_path)
    d = next((tmp_path / 'out').glob('**/i144_srccone_32124/eval/epoch_115/i144_srccone_32124'))
    (d / 'log_adabn_20261221-210000.txt').write_text(log(32124, 'source', 'none'))   # crop missing
    assert R.main(args) == 1
    pr = json.load(open(tmp_path / 'res' / 'item144_read.json'))['part1']['problems']
    assert any('stats_point_crop none, expected cone' in x for x in pr['S_667'])


def test_c4_flags_far_reestimate(tmp_path):
    args = make(tmp_path)
    for job in (41381,):
        d = next((tmp_path / 'out').glob(f'**/i144_srcfull_{job}/eval/epoch_115/i144_srcfull_{job}'))
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
        write_run(tmp_path / 'out', R.tag('srcfull', job), STORED, (np.full(4, 0.08), np.ones(4)), log(job, 'source'))
    assert R.main(args) == 0
    assert json.load(open(tmp_path / 'res' / 'item144_read.json'))['part1']['readings']['h_over_half'] == ['ACC_666']


def test_c5_none_off_record(tmp_path):
    args = make(tmp_path, none_rows={32124: 69.40, 41381: 80.55, 41382: 81.01})
    assert R.main(args) == 1
    pr = json.load(open(tmp_path / 'res' / 'item144_read.json'))['part2']['problems']
    assert list(pr) == ['32124'] and pr['32124'][0].startswith('c5:')


def load_adabn_eval():
    spec = importlib.util.spec_from_file_location('adabn_eval_item144', ROOT / 'tools' / 'analysis' / 'adabn_eval.py')
    sys.path.insert(0, str(ROOT / 'tools'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_adabn_eval_guard_allows_source_crop():
    m = load_adabn_eval()
    a = lambda **k: SimpleNamespace(**dict(dict(stats='target', layers=None, bev_mask='none',  # noqa: E731
                                                stats_point_crop='none'), **k))
    m.check_args(a(stats='source', stats_point_crop='cone'))           # item 144
    m.check_args(a(stats='target', stats_point_crop='cone', bev_mask='cone'))   # item 80, unchanged
    for bad in (a(stats='source_all', stats_point_crop='cone'), a(stats='none', stats_point_crop='cone'),
                a(stats='source', stats_point_crop='cone', layers='^x'), a(stats='source', bev_mask='cone')):
        with pytest.raises(SystemExit):
            m.check_args(bad)
