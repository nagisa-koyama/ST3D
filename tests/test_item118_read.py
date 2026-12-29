"""Item 118 (experiments_md T05 §5 item 118): IA-SSD's lattice term at a second training seed."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item118_read as m  # noqa: E402

LOGS = ROOT / 'tools' / 'logs'


def _have(*job):
    return all(len(list(LOGS.glob('error_%d_*.txt' % j))) == 1 for j in job) and m.R98.exists()


def train_log(seed=667, run='i118', tag='a', epochs=7, batch='6 (6 per GPU x 1 GPU)', lr='0.01', pts=14485, fixed='True'):
    t = '[2026-12-11 00:00:00,000  '
    return [t + 'train.py 179  INFO]  global batch size: ' + batch,
            t + 'train.py 183  INFO]  cfg_file         a.yaml', t + 'train.py 183  INFO]  epochs           %d' % epochs,
            t + 'train.py 183  INFO]  extra_tag        ' + tag, t + 'train.py 183  INFO]  fix_random_seed  ' + fixed,
            t + 'train.py 183  INFO]  seed             %d' % seed, t + 'train.py 183  INFO]  run_name         ' + run,
            t + 'config.py 13  INFO]  cfg.LOCAL_RANK: 0', t + 'config.py 10  INFO]  ', 'cfg.OPTIMIZATION = edict()',
            t + 'config.py 13  INFO]  cfg.OPTIMIZATION.LR: ' + lr,
            t + 'point_calibration.py 106  INFO]  point calibration: measured waymo over 1000 frames, %d pts/frame in range' % pts,
            t + 'test.py 302  INFO]  cfg_file         b.yaml', t + 'config.py 13  INFO]  cfg.OPTIMIZATION.LR: 9']


@pytest.mark.parametrize('d, want', [
    ((1.76, 3.0), 'above, provisional'), ((8.71, 9.0), 'above'), ((1.76, 1.0), 'within 2 AP'), ((1.7, -1.5), 'within 2 AP, seeds'),
    ((6.0, -0.5), 'not interpreted, seeds differ by over 3 AP: sign only'), ((-3.0, -2.0), 'below, provisional'),
    ((8.0, 14.0), 'above, seeds differ by over 3 AP: sign only'), ((2.0, 2.0), 'above, provisional')])
def test_words(d, want):
    assert m.word(d).startswith(want), m.word(d)
    assert ('sign only' in m.word(d)) == (abs(d[0] - d[1]) > 3)


def test_twin_check_accepts_only_the_seed():
    old = m.setup(train_log(666, 'i98', 'b'))
    assert len(old['cfg']) == 3 and old['cal'] == [('waymo', 1000, 14485)] and old['args']['epochs'] == '7'   # stops at test.py
    assert m.twin_problems(m.setup(train_log()), old) == []
    for kw, why in ((dict(seed=666), 'seed 666'), (dict(fixed='False'), 'fix_random_seed False'), (dict(epochs=8), 'epochs 8 / 7'),
                    (dict(batch='6 (3 per GPU x 2 GPU)'), 'global batch size'), (dict(lr='0.02'), 'configuration differs'),
                    (dict(pts=14000), 'over 2 %')):
        assert any(why in x for x in m.twin_problems(m.setup(train_log(**kw)), old)), (kw, why)
    assert m.twin_problems(m.setup([]), m.setup([])) != []       # an empty log never passes


def test_jobs_file_refuses_twins_and_repeats(tmp_path):
    f = tmp_path / 'jobs.tsv'
    f.write_text('W P 40001\nK L 40002\n')
    assert m.jobs(tmp_path) == {('W', 'P'): 40001, ('K', 'L'): 40002}
    for bad in ('W P 38482\n', 'W P 40001\nW P 40002\n', 'L64 C1 40003\n'):
        f.write_text(bad)
        with pytest.raises(ValueError):
            m.jobs(tmp_path)


def test_adabn_check_redraw_and_miss():
    v = dict(car=(50.0, 36.0), spread=0.04)                       # passes within 49.93-50.07
    line = 'P_%s_40001 %.4f 36.0 22.0 18.0 0 abcd1234 %s'
    s = lambda *x: m.parse_summary('# columns\n' + '\n'.join(x))  # noqa: E731
    t = line % ('target', 53.0, '1000_of_31617_train')
    ok = m.adabn_row(s(line % ('none', 50.06, 'no_reestimation'), t), 'P', 40001, v)
    assert ok['none']['bev'] == 50.06 and ok['target']['bev'] == 53.0
    miss = line % ('none', 50.08, 'no_reestimation')
    assert m.adabn_row(s(miss, t), 'P', 40001, v)['miss'].startswith('none ')
    assert m.adabn_row(s(miss, line % ('none_d2', 50.0, 'no_reestimation'), t), 'P', 40001, v)['none']['bev'] == 50.0
    assert 'target' in m.adabn_row(s(line % ('none', 50.0, 'no_reestimation')), 'P', 40001, v)['miss']
    assert 'miss' in m.adabn_row(s(line % ('none', 50.0, 'no_reestimation'), t), 'P', 40002, v)      # another job's scorings


@pytest.mark.parametrize('t, r', sorted(m.TWIN))
def test_seed_666_rows_reproduce_item_98(t, r):
    """The path a seed-667 row takes, run on its seed-666 twin: item 98's recorded value, and no value under the other seed."""
    job = m.TWIN[(t, r)]
    if not _have(job):
        pytest.skip('logs of item 98 not here')
    v = m.new_value(t, r, job, m.R98, seed=666)
    assert 'problem' not in v, v
    assert v['car'] == pytest.approx(m.old_value(t, r), abs=1e-6)
    if t != 'PGT':                                                # PGT is scored in-run: its seed is checked by twin_problems
        assert 'problem' in m.new_value(t, r, job, m.R98, seed=667)
    s = m.setup(m.K.log_lines(job))
    assert m.twin_problems(s, s, seed=666) == [] and 'seed 666' in m.twin_problems(s, s)[0]


def test_waymo_checkpoint_of_another_run_is_a_problem():
    if not _have(38482):
        pytest.skip('logs of item 98 not here')
    L = [x.replace('-dnn17eih/files/ckpt', '-aaaaaaaa/files/ckpt') for x in m.K.log_lines(38482)]
    assert 'problem' in m.waymo_value(L, 38482, 'P', 666)


def test_two_real_seeds_of_one_configuration_pass_the_twin_check():
    """CenterPoint's PandaSet-GT P row at seeds 666 and 667 (item 73): one configuration, two jobs."""
    if not _have(37743, 37857):
        pytest.skip('logs of item 73 not here')
    a, b = (m.setup(m.K.log_lines(j)) for j in (37857, 37743))
    assert m.twin_problems(a, b) == [] and len(a['cfg']) > 50


def test_item_109_driver_never_mixes_seeds():
    """SEED=667 without JOBS, or with a row missing from JOBS, must not fall back to the seed-666 checkpoints."""
    sh = str(ROOT / 'tools' / 'scripts' / '_item109_iassd_adabn_20261207.sh')
    for env in (dict(SEED='667', ROWS='P L'), dict(SEED='667', ROWS='P L', JOBS='P=1')):
        r = subprocess.run(['bash', sh, 'waymo'], env=dict(env, DRY='1', PATH='/usr/bin:/bin'), capture_output=True, text=True)
        assert r.returncode == 2 and 'adabn_eval' not in r.stdout, (env, r)


def test_report_counts_and_json(tmp_path):
    T = {t: dict(bev=(5.0, 6.0), d3=(1.0, 1.0), mean=5.5, range=1.0, word='above') for t in m.NAMES}
    T['K'].update(word='within 2 AP', range=3.5)
    text = m.report(dict(rows={}, terms=T, missing=[]))
    assert 'above on 4 of 5 targets; the two seeds within 3 AP on 4 of 5' in text
    json.dumps(T)
