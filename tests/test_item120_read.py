"""Item 120 (experiments_md T05 §5 item 120): IA-SSD's density term at a second training seed."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item120_read as m  # noqa: E402

LOGS = ROOT / 'tools' / 'logs'


def _have(*job):
    return all(len(list(LOGS.glob('error_%d_*.txt' % j))) == 1 for j in job) and m.R98.exists()


def train_log(seed=667, ddp='True', sync='True', batch='6 (3 per GPU x 2 GPUs)', port='22442', launcher='pytorch'):
    t = '[2026-12-12 00:00:00,000  '
    return [t + 'train.py 179  INFO]  global batch size: ' + batch,
            t + 'train.py 183  INFO]  launcher         ' + launcher, t + 'train.py 183  INFO]  tcp_port         ' + port,
            t + 'train.py 183  INFO]  cfg_file         a.yaml', t + 'train.py 183  INFO]  sync_bn          ' + sync,
            t + 'train.py 183  INFO]  fix_random_seed  True', t + 'train.py 183  INFO]  seed             %d' % seed,
            t + 'train.py 183  INFO]  ddp_sampler_seed ' + ddp, t + 'train.py 183  INFO]  run_name         r%d' % seed,
            t + 'config.py 13  INFO]  cfg.OPTIMIZATION.LR: 0.01']


def test_waymo_oracle_alone_must_add_the_sampler_seed():
    twin = train_log(666, ddp='False')
    assert m.twin_check('W', 'O', train_log(), twin) == []
    assert any('ddp_sampler_seed False' in x for x in m.twin_check('W', 'O', train_log(ddp='False'), twin))
    assert any('sync_bn False' in x for x in m.twin_check('W', 'O', train_log(sync='False'), twin))
    assert any('global batch size' in x for x in m.twin_check('W', 'O', train_log(batch='6 (6 per GPU x 1 GPU)'), twin))
    # any other row: a sampler-seed difference is an argument difference
    assert any('ddp_sampler_seed True / False' in x for x in m.twin_check('K', 'O', train_log(), twin))


def test_waymo_oracle_port_is_drawn_per_run():
    """The 2-GPU launcher draws --tcp_port at random (39781: 45452, twin 38380: 22442); it is no difference of recipe."""
    twin = train_log(666, ddp='False')
    assert m.twin_check('W', 'O', train_log(port='45452'), twin) == []
    assert any('tcp_port' in x for x in m.twin_check('W', 'O', train_log(port='None'), twin))
    assert any('launcher none' in x for x in m.twin_check('W', 'O', train_log(port='45452', launcher='none'), twin))
    # a 1-GPU row keeps the port in the argument comparison
    assert any('tcp_port 45452 / 22442' in x for x in m.twin_check('K', 'O', train_log(port='45452', ddp='False'), twin))


@pytest.mark.skipif(not _have(38380, 39781), reason='needs the logs of 38380 and 39781')
def test_waymo_oracle_39781_against_its_twin():
    """Item 120's Waymo oracle against 38380 on the real logs, read in its first minutes (calibration lines come later)."""
    p = m.twin_check('W', 'O', m.K.log_lines(39781), m.K.log_lines(38380))
    assert not [x for x in p if 'argument' in x or 'tcp_port' in x or 'sampler' in x or 'batch' in x or 'resolved' in x]


def test_jobs_file(tmp_path):
    f = tmp_path / 'jobs.tsv'
    f.write_text('W O 40001 40002\nK C1 40003\n')
    assert m.jobs(tmp_path) == {('W', 'O'): (40001, 40002), ('K', 'C1'): (40003, None)}
    for bad in ('W O 40001\n', 'K C1 40003 40004\n', 'W O 38380 40002\n', 'W O 40001 38381\n', 'W O 40001 40001\n',
                'K C1 40003\nK C1 40004\n', 'W P 40005\n', 'K C1 38544\n'):
        f.write_text(bad)
        with pytest.raises(ValueError):
            m.jobs(tmp_path)


def test_old_values_come_from_the_named_twins(tmp_path):
    if not m.R98.exists():
        pytest.skip('item 98 records not here')
    assert m.old_value('W', 'O') == pytest.approx((64.4493, 53.1148))
    assert m.old_value('K', 'O')[0] - m.old_value('K', 'C1')[0] == pytest.approx(5.62, abs=0.005)
    assert m.old_value('PGT', 'O')[0] - m.old_value('PGT', 'C1')[0] == pytest.approx(20.39, abs=0.005)
    d = json.load(open(m.R98 / 'item98_L64_C1.json'))
    d['oracle_job'] = '38489'
    (tmp_path / 'item98_L64_C1.json').write_text(json.dumps(d))
    with pytest.raises(ValueError):
        m.old_value('L64', 'O', tmp_path)


@pytest.mark.parametrize('t, r', sorted(m.TWIN))
def test_seed_666_rows_reproduce_item_98(t, r):
    """The path a seed-667 row takes, run on its seed-666 twin: item 98's recorded value, and no value under the other seed."""
    job = m.TWIN[(t, r)]
    sj = m.TWIN_SCORING.get((t, r))
    if not _have(job, *([sj] if sj else [])):
        pytest.skip('logs of item 98 not here')
    sl = m.K.log_lines(sj) if sj else None
    v = m.new_value(t, r, job, m.R98, seed=666, score_lines=sl)
    assert 'problem' not in v, v
    assert v['car'] == pytest.approx(m.old_value(t, r), abs=1e-6)
    if t != 'PGT' and (t, r) != ('P64', 'O'):          # in-run rule-A rows: their seed is checked by the twin check
        assert 'problem' in m.new_value(t, r, job, m.R98, seed=667, score_lines=sl)
    lines = m.K.log_lines(job)
    if (t, r) != ('W', 'O'):
        assert m.twin_check(t, r, lines, lines, seed=666) == []
    else:                                               # the twin itself did not pass --ddp_sampler_seed
        assert m.twin_check(t, r, lines, lines, seed=666) == ['ddp_sampler_seed False, sync_bn True (want True, True)']


def test_waymo_oracle_scorings_must_use_its_own_checkpoint():
    if not _have(38380, 38381):
        pytest.skip('logs of item 98 not here')
    sl = [x.replace('-rweivxer/files/ckpt', '-aaaaaaaa/files/ckpt') for x in m.K.log_lines(38381)]
    assert 'problem' in m.waymo_o_value(m.K.log_lines(38380), sl, 38380, 666)
    assert 'problem' in m.waymo_o_value(m.K.log_lines(38380), m.K.log_lines(38381), 38381, 666)   # tags name the training job


def test_gate_script_tags_follow_the_seed():
    """The Waymo oracle's scoring script names the seed the reader looks for, and keeps 666 by default."""
    s = (ROOT / 'tools' / 'scripts' / '_item98_gate_evals_20261205.sh').read_text()
    assert 'SEED=${SEED:-666}' in s and 'tag=i98_W_O_x4_s${SEED}_${J}_r$r' in s and 's666' not in s.split('set -u', 1)[1]


def test_launcher_dry_run():
    if shutil.which('awk') is None:
        pytest.skip('no awk')
    r = subprocess.run(['bash', str(ROOT / 'tools' / 'scripts' / '_item120_launch_20261212.sh')],
                       env=dict(DRY='1', PATH='/usr/bin:/bin'), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    sub = [x.replace('\\', '') for x in r.stderr.split('\n') if x.strip()]   # printf %q escapes spaces, $ and brackets
    rows = [x for x in sub if '--job-name=i120' in x and 'WOsc' not in x and 'read' not in x]
    assert len(rows) == 12 and len(sub) == 14, sub
    assert all('--seed 667' in x and 's666' not in x and 'node[01-03]' in x for x in rows)
    wo = [x for x in rows if '--job-name=i120WO ' in x]
    assert len(wo) == 1 and '--gres=gpu:2' in wo[0] and '--sync_bn --seed 667 --ddp_sampler_seed' in wo[0]
    assert all('--gres=gpu:1' in x and '--sync_bn' not in x and 'ddp_sampler_seed' not in x for x in rows if x not in wo)
    sc = [x for x in sub if 'i120WOsc' in x]
    assert len(sc) == 1 and 'SEED=667 bash scripts/_item98_gate_evals_20261205.sh' in sc[0]
    for t, rr in m.TWIN:
        if (t, rr) != ('W', 'O'):
            x = [y for y in rows if '--job-name=i120%s%s ' % (t, rr) in y]
            assert len(x) == 1 and ('i120_%s_%s_x4_s667' % (t, rr)) in x[0], (t, rr)
    assert '12 rows submitted' in r.stdout


def test_report_counts():
    T = {t: dict(bev=(5.0, 6.0), d3=(1.0, 1.0), mean=5.5, range=1.0, word='above') for t in m.NAMES}
    T['K'].update(word='within 2 AP', range=3.5)
    text = m.report(dict(rows={}, terms=T, missing=[]))
    assert re.search(r'above on 5 of 6 targets; the two seeds within 3 AP on 5 of 6 \(CenterPoint: 4 of 6\)', text), text
