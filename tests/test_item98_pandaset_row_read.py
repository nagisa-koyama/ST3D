"""Item 98 (experiments_md T05 §5 item 98): the PandaSet row reader tools/analysis/item98_pandaset_row_read.py. Synthetic
inputs give the value and O - row; each wrong input (another config, another run's result.pkl, another device or cone, a
P64 scoring of another checkpoint, a missing table line) must give PROBLEM and no value (bug_prevention_checklist rule 9).
On real data the reader must give 38488's gate value 82.15 / 73.37 (read 2026-12-07 15:35 JST), and, inside the container,
pandaset_eval_protocols.py must give the same from 38488's epoch-115 result.pkl."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item98_pandaset_row_read as m  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/item98/'
RUN_O, RUN_R = 'abcd1234', 'wxyz9876'
HDR = 'row                                              as_scored            rule_A\n'


def train_log(cfg, run):
    return ['[2026-12-07 10:00:00,000  train.py 180  INFO]  cfg_file         %s' % cfg,
            'wandb: Run data is saved locally in /storage/wandb/run-20261207_100000-%s' % run]


def scoring_log(cfg, ckpt, tag):
    return ['[2026-12-08 10:00:00,000  test.py 302  INFO]  cfg_file         %s' % cfg,
            '[2026-12-08 10:00:00,000  test.py 302  INFO]  extra_tag        20261206_i98',
            '[2026-12-08 10:00:00,000  test.py 302  INFO]  ckpt             %s' % ckpt,
            '[2026-12-08 10:00:00,000  test.py 302  INFO]  eval_tag         %s' % tag,
            'wandb: Run data is saved locally in /home/koyama/code/ST3D/tools/wandb/run-20261208_100000-zzzz0000']


def pkl(run):
    return '/home/koyama/data/wandb/run-20261207_100000-%s/files/eval/eval_with_train/epoch_115/val/result.pkl' % run


def table(label, a, b):
    return HDR + '%-48s %7.2f / %6.2f %7.2f / %6.2f\n' % ((label,) + a + b)


def pgt_inputs(row='P', job='40001', cfg=None, run=RUN_R, entry_pkl=None, device=1, cone=True, line_label=None):
    label = 'PGT_%s (job %s)' % (row, job)
    lines = train_log(cfg or m.TARGETS['PGT']['cfgs'][row], run)
    return (lines, table(line_label or label, (20.0, 18.0), (70.25, 60.5)),
            [[label, entry_pkl or pkl(run), device, cone]])


def oracle_pgt():
    label = 'PGT_O (job 38488)'
    return (train_log(m.TARGETS['PGT']['cfgs']['O'], RUN_O), table(label, (25.53, 22.71), (82.15, 73.37)),
            [[label, pkl(RUN_O), 1, True]])


def test_pgt_row_value():
    out = m.read('PGT', 'P', '40001', '38488', pgt_inputs(), oracle_pgt())
    assert 'problem' not in out, out
    assert out['row_value']['rule_a'] == (70.25, 60.5) and out['oracle_value']['rule_a'] == (82.15, 73.37)
    assert out['o_minus_row'] == pytest.approx((11.90, 12.87))
    assert 'O - P: +11.90 BEV / +12.87 3D' in m.report(out)


@pytest.mark.parametrize('kw,why', [
    (dict(cfg=A + 'iassd-x4-latcount-pb-pandargt.yaml'), 'training log'),
    (dict(entry_pkl=pkl('other000')), 'in-run epoch-115 file'),
    (dict(entry_pkl=pkl(RUN_R).replace('epoch_115', 'epoch_114')), 'in-run epoch-115 file'),
    (dict(device=0), 'device'),
    (dict(cone=False), 'cone'),
    (dict(line_label='PGT_L (job 40001)'), 'no line'),
])
def test_pgt_wrong_input_is_a_problem(kw, why):
    out = m.read('PGT', 'P', '40001', '38488', pgt_inputs(**kw), oracle_pgt())
    assert 'problem' in out and 'o_minus_row' not in out, out
    assert why in out['problem'], out['problem']
    assert 'PROBLEM' in m.report(out)


def test_wrong_header_is_a_problem():
    lines, txt, ent = pgt_inputs()
    out = m.read('PGT', 'P', '40001', '38488', (lines, txt.replace('rule_A', 'in_range'), ent), oracle_pgt())
    assert 'problem' in out and 'header' in out['problem']


def p64_inputs(row='C1', job='40005', ckpt_run=RUN_R, ckpt_epoch=115, tag=None, scoring_cfg=None, entry_pkl=None):
    t = m.TARGETS['P64']
    tag = tag or m.scoring_tag(row, job)
    ck = '/home/koyama/data/wandb/run-20261207_100000-%s/files/ckpt/checkpoint_epoch_%d.pth' % (ckpt_run, ckpt_epoch)
    lines = train_log(t['cfgs'][row], RUN_R) + scoring_log(scoring_cfg or t['scoring'], ck, tag)
    label = 'P64_%s (job %s)' % (row, job)
    return (lines, table(label, (30.0, 20.0), (60.0, 45.0)), [[label, entry_pkl or m.scoring_pkl(row, job), 0, False]])


def oracle_p64():
    label = 'P64_O (job 38487)'
    return (train_log(m.TARGETS['P64']['cfgs']['O'], RUN_O), table(label, (40.0, 30.0), (77.0, 65.0)),
            [[label, pkl(RUN_O), 0, False]])


def test_p64_row_value():
    out = m.read('P64', 'C1', '40005', '38487', p64_inputs(), oracle_p64())
    assert 'problem' not in out, out
    assert out['o_minus_row'] == pytest.approx((17.0, 20.0))
    assert m.scoring_pkl('C1', '40005').endswith('iassd-x4-pb-evalonly-on-pandar64/20261206_i98/eval/epoch_115/val/'
                                                 'i98_P64_C1_x4_s666_40005/result.pkl')


@pytest.mark.parametrize('kw,why', [
    (dict(ckpt_run='other000'), 'scoring'),                         # another run's checkpoint
    (dict(ckpt_epoch=114), 'scoring'),
    (dict(scoring_cfg=A + 'iassd-x4-oracle-pb-pandar64.yaml'), 'scoring'),   # the oracle's file, not the second name
    (dict(tag='i98_P64_C1_x4_s666_40006'), 'scoring'),
    (dict(entry_pkl=pkl(RUN_R)), 'is not the scoring'),             # the in-run (nuScenes) result.pkl
])
def test_p64_wrong_input_is_a_problem(kw, why):
    out = m.read('P64', 'C1', '40005', '38487', p64_inputs(**kw), oracle_p64())
    assert 'problem' in out and 'o_minus_row' not in out, out
    assert why in out['problem'], out['problem']


def oracle_p64_rescored(ckpt_run=RUN_O, ckpt_epoch=115, tag=None, scoring_cfg=None, in_own_log=False, lines_given=True):
    """38487 re-scored by another job (40100): the test.py lines sit in that job's log, the entry names the scoring's pkl."""
    label = 'P64_O (job 38487)'
    ck = '/home/koyama/data/wandb/run-20261207_100000-%s/files/ckpt/checkpoint_epoch_%d.pth' % (ckpt_run, ckpt_epoch)
    s_lines = scoring_log(scoring_cfg or m.TARGETS['P64']['scoring'], ck, tag or m.scoring_tag('O', '38487'))
    own = train_log(m.TARGETS['P64']['cfgs']['O'], RUN_O) + (s_lines if in_own_log else [])
    return (own, table(label, (40.0, 30.0), (77.0, 65.0)), [[label, m.scoring_pkl('O', '38487'), 0, False]],
            s_lines if (lines_given and not in_own_log) else None, '40100' if not in_own_log else None)


def test_p64_oracle_rescored_is_accepted():
    out = m.read('P64', 'C1', '40005', '38487', p64_inputs(), oracle_p64_rescored())
    assert 'problem' not in out, out
    assert out['o_minus_row'] == pytest.approx((17.0, 20.0))
    assert out['oracle_value']['scoring'] == 'eval-only, job 40100'
    assert 're-scoring of its epoch-115 checkpoint (eval-only, job 40100)' in m.report(out)
    out = m.read('P64', 'C1', '40005', '38487', p64_inputs(), oracle_p64_rescored(in_own_log=True))
    assert 'problem' not in out, out                                 # a scoring inside 38487's own job is accepted too
    assert m.read('P64', 'C1', '40005', '38487', p64_inputs(), oracle_p64())['oracle_value']['scoring'] == 'in-run'


@pytest.mark.parametrize('kw', [dict(ckpt_run=RUN_R), dict(ckpt_epoch=114), dict(tag='i98_P64_O_x4_s666_38488'),
                                dict(scoring_cfg=A + 'iassd-x4-lattice-pb-pandargt.yaml'), dict(lines_given=False)])
def test_p64_oracle_rescored_wrong_is_a_problem(kw):
    out = m.read('P64', 'C1', '40005', '38487', p64_inputs(), oracle_p64_rescored(**kw))
    assert 'problem' in out and 'scoring i98_P64_O_x4_s666_38487' in out['problem'], out


def test_gate_line_only_for_o():
    o = m.read('P64', 'O', '38487', '38487', oracle_p64(), oracle_p64())
    assert 'gate: bar 76.67 / 64.26: PASSES' in m.report(o) and 'O - O' not in m.report(o)
    lines, _, ent = oracle_p64()
    low = (lines, table('P64_O (job 38487)', (40.0, 30.0), (77.0, 64.0)), ent)
    assert 'gate: bar 76.67 / 64.26: BELOW BAR' in m.report(m.read('P64', 'O', '38487', '38487', low, low))
    pgt_low = (pgt_inputs(row='O', job='38488', run=RUN_O)[0], table('PGT_O (job 38488)', (25.0, 22.0), (76.70, 73.37)),
               oracle_pgt()[2])
    assert 'BELOW BAR' in m.report(m.read('PGT', 'O', '38488', '38488', pgt_low, pgt_low))
    row = m.report(m.read('PGT', 'P', '40001', '38488', pgt_inputs(), oracle_pgt()))
    assert 'gate' not in row and 'bar' not in row and 'O - P' in row


def test_p64_inputs_follow_the_sidecar(tmp_path, monkeypatch):
    """inputs() reads the scoring job's log when item98_P64_O_scoring.json names another job."""
    import json as _json
    (tmp_path / 'item98_P64_O.txt').write_text('t')
    (tmp_path / 'item98_P64_O.json').write_text(_json.dumps([['P64_O (job 38487)', 'x', 0, False]]))
    (tmp_path / 'item98_P64_O_scoring.json').write_text(_json.dumps({'train_job': '38487', 'scoring_job': '40100'}))
    seen = []
    monkeypatch.setattr(m, 'log_lines', lambda j: seen.append(str(j)) or ['log of %s' % j])
    got = m.inputs('P64', 'O', '38487', str(tmp_path))
    assert sorted(seen) == ['38487', '40100'] and got[3] == ['log of 40100'] and got[4] == '40100'
    (tmp_path / 'item98_P64_O_scoring.json').write_text(_json.dumps({'train_job': '38487', 'scoring_job': '38487'}))
    seen.clear()
    got = m.inputs('P64', 'O', '38487', str(tmp_path))
    assert seen == ['38487'] and got[3] is None


def test_unknown_target_or_row():
    with pytest.raises(ValueError):
        m.read('KITTI', 'P', '1', '2', pgt_inputs(), oracle_pgt())
    with pytest.raises(ValueError):
        m.read('PGT', 'C2', '1', '2', pgt_inputs(), oracle_pgt())


def _have_38488():
    return os.path.exists('/home/koyama/data/item98/item98_PGT_O.txt') and m.log_path('38488') is not None


def test_real_38488_gate_value():
    if not _have_38488():
        pytest.skip('38488\'s rule-A files or log not present')
    d = '/home/koyama/data/item98'
    out = m.read('PGT', 'O', '38488', '38488', m.inputs('PGT', 'O', '38488', d), m.inputs('PGT', 'O', '38488', d))
    assert 'problem' not in out, out
    assert out['oracle_value']['rule_a'] == (82.15, 73.37)
    assert out['oracle_value']['wandb'] == '82vsnetl'


def test_real_38488_recomputed_from_result_pkl(tmp_path):
    """pandaset_eval_protocols.py on 38488's epoch-115 result.pkl, PandarGT in the cone, rule A: 82.15 / 73.37 (minutes;
    container only)."""
    pytest.importorskip('numpy')
    if not _have_38488():
        pytest.skip('38488\'s rule-A files or log not present')
    entries = json.load(open('/home/koyama/data/item98/item98_PGT_O.json'))
    if not os.path.exists(entries[0][1]):
        pytest.skip('38488\'s result.pkl not present')
    rows = tmp_path / 'rows.json'
    rows.write_text(json.dumps(entries))
    res = subprocess.run([sys.executable, 'analysis/pandaset_eval_protocols.py', '--rows_json', str(rows), '--protocols',
                          'as_scored', 'rule_A'], cwd=str(ROOT / 'tools'), capture_output=True, text=True, timeout=3600)
    assert res.returncode == 0, res.stderr[-2000:]
    protos, got = m.parse_table(res.stdout)
    assert protos == ['as_scored', 'rule_A']
    assert got['PGT_O (job 38488)'][1] == (82.15, 73.37), got
