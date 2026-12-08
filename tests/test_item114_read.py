"""Item 114 (experiments_md T05 §5 item 114): the reader's words (manuscript rule III-C), its checks, and that the successor's
plan produces every label the reader needs, with configs that exist and the procedure checks first."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item114_read as R  # noqa: E402

SCRIPT = TOOLS / 'scripts' / '_item114_eval_20261208.sh'


def _line(label, bev, d3=10.0, rc=0, swapped='NA'):
    return f'{label} {bev} {d3} {rc} wb{label[:3]} {swapped}'


def build(pair, ln=(30.0, 31.0), none=None, ada=(27.0, 28.0), src_ln=(80.0, 80.5), src_bn=(81.0, 81.5), drop=(),
          swap=None, rc=None):
    """SUMMARY_666 / SUMMARY_667 rows for one pair; `none` defaults to the procedure-check record at seed 667."""
    p = R.PAIRS[pair]
    pc_label, pc_rec = p['pc']
    if none is None:
        none = (25.0, pc_rec if pc_label == 'BN_none_s667' else 26.0)
    vals = dict(LN=ln, none=none, ada=ada, src_LN=src_ln, src_BN=src_bn)
    swap, rc = swap or {}, rc or {}
    l666, l667 = [], []
    for role in R.ROLES:
        sw = R.N_SWAPPED if role in R.LN_ROLES else 'NA'
        lab = p['s666'][role]
        if lab is not None and (666, role) not in drop:
            l666.append(_line(lab, vals[role][0], swapped=swap.get((666, role), sw), rc=rc.get((666, role), 0)))
        lab = R.S667[role]
        if (667, role) not in drop:
            l667.append(_line(lab, vals[role][1], swapped=swap.get((667, role), sw), rc=rc.get((667, role), 0)))
    if pc_label == 'pc_none':
        l667.append(_line('pc_none', pc_rec, rc=rc.get('pc', 0)))
    return R.parse(l666), R.parse(l667)


@pytest.mark.parametrize('d, want', [
    ((2.5, 1.5), 'LN above'), ((2.0, 2.0), 'LN above'), ((-2.5, -1.5), 'LN below'), ((-2.0, -2.0), 'LN below'),
    ((1.0, 2.5), 'within 2 AP'), ((1.99, 1.99), 'within 2 AP'), ((-3.0, 1.0), 'within 2 AP'),
    ((5.0, -0.5), 'not interpreted'), ((-5.0, 0.5), 'not interpreted'), ((4.0, 0.0), 'not interpreted'),
])
def test_word_iii_c(d, want):
    assert R.word_iii_c(list(d))[1] == want


@pytest.mark.parametrize('pair', list(R.PAIRS))
def test_complete_pair_is_read(pair):
    r666, r667 = build(pair)
    r = R.readings(pair, r666, r667)
    assert r['problems'] == []
    # LN 30 / 31 against AdaBN 27 / 28: d +3 / +3
    assert r['H_ada'] == 'LN above' and r['H_ada_detail']['d'] == pytest.approx([3.0, 3.0])
    assert r['source'] == 'no source flag'


def test_pf2ps_takes_the_seed666_source_reference_from_the_record():
    r666, r667 = build('pf2ps')
    assert 'src_BN_s666' not in r666
    r = R.readings('pf2ps', r666, r667)
    assert r["values"]["src_BN"] == [81.75, 81.5]


@pytest.mark.parametrize('pair', list(R.PAIRS))
def test_procedure_check_gate(pair):
    lab, rec = R.PAIRS[pair]['pc']
    r666, r667 = build(pair)
    r667[lab]['bev'] = rec + 0.04
    assert R.readings(pair, r666, r667)['problems'] == []
    r667[lab]['bev'] = rec + 0.06
    r = R.readings(pair, r666, r667)
    assert r['problems'] and r['H_ada'] == 'not read' and r['H_none'] == 'not read'


@pytest.mark.parametrize('seed, role', [(666, 'LN'), (667, 'LN'), (667, 'ada'), (667, 'src_LN'), (666, 'none')])
def test_a_missing_row_blocks_the_pair(seed, role):
    r666, r667 = build('l2n', drop=((seed, role),))
    assert R.readings('l2n', r666, r667)['problems']


def test_ln_rows_must_log_34_swapped_layers_and_bn_rows_none():
    r666, r667 = build('w2n', swap={(667, 'LN'): 'NA'})
    assert any('replaced layers' in p for p in R.readings('w2n', r666, r667)['problems'])
    r666, r667 = build('w2n', swap={(667, 'ada'): '34'})
    assert any('BN row' in p for p in R.readings('w2n', r666, r667)['problems'])


def test_a_failed_step_blocks_the_pair():
    r666, r667 = build('p2n', rc={(667, 'LN'): 1})
    assert R.readings('p2n', r666, r667)['problems']
    r666, r667 = build('w2n', rc={'pc': 1})
    assert R.readings('w2n', r666, r667)['problems']


def test_unstable_rows_and_source_flag():
    r666, r667 = build('ps2pf', ada=(68.0, 72.5), src_ln=(60.0, 61.0), src_bn=(70.0, 70.0))
    r = R.readings('ps2pf', r666, r667)
    assert 'ada' in r['unstable'] and 'LN' not in r['unstable']
    assert r['source'] == 'source flag'


def test_item74b_word_is_beside_and_does_not_change_the_word():
    # d +4 / +4: III-C "LN above"; item 74b's words need d >= 5 for "beats", so "no verdict" beside
    r666, r667 = build('l2n', ln=(31.0, 32.0))
    r = R.readings('l2n', r666, r667)
    assert r['H_ada'] == 'LN above' and r['H_ada_detail']['item74b_word'] == 'no verdict'


def _plan():
    text = SCRIPT.read_text()
    body = text.split('PLAN=(', 1)[1].split('\n)', 1)[0]
    rows = re.findall(r'"([^"]+)"', body)
    subst = {'$A': 'cfgs/da-ieee-access', '$B': 'cfgs/da-ieee-access-b1', '$D': 'cfgs/da-ieee-access-analysis/item74'}
    out = []
    for r in rows:
        f = r.split('|')
        assert len(f) == 8, r
        cfg = f[3]
        for k, v in subst.items():
            cfg = cfg.replace(k, v)
        out.append(dict(pair=f[0], label=f[1], kind=f[2], cfg=cfg, job=f[4], epoch=f[5], rule_a=f[6], check=f[7]))
    return out


def test_successor_plan_gives_the_reader_every_label():
    plan = _plan()
    for pair, p in R.PAIRS.items():
        labels = {e['label'] for e in plan if e['pair'] == pair}
        if pair == 'ps2pf':  # its source check is p2n's (scripts: SHARED_SRC)
            labels |= {e['label'] for e in plan if e['pair'] == 'p2n' and e['label'].startswith('src_')}
        assert set(R.S667.values()) | {p['pc'][0]} <= labels, pair
    assert 'SHARED_SRC="ps2pf<p2n"' in SCRIPT.read_text()


def test_successor_plan_configs_exist_and_checks_come_first():
    plan = _plan()
    for e in plan:
        assert (TOOLS / e['cfg']).is_file(), e['cfg']
        assert e['kind'] in ('c', 'a')
    checks = [e for e in plan if e['check'] == '1']
    assert [e['pair'] for e in checks] == ['l2n', 'pf2ps', 'w2n', 'p2n', 'ps2pf']
    assert all(e['label'] == R.PAIRS[e['pair']]['pc'][0] and e['kind'] == 'c' for e in checks)
    assert plan[:len(checks)] == checks
    # LN rows go through an LN config; BN references never do
    for e in plan:
        is_ln = e['label'] in ('LN_s667', 'src_LN_s667')
        assert ('-ln.yaml' in e['cfg']) == is_ln, e
    # rule A exactly on the PandaSet rows, in PandarGT's cone where the pair is scored there
    for e in plan:
        if e['pair'] in ('pf2ps', 'ps2pf') or (e['pair'] == 'p2n' and e['label'].startswith('src_')):
            assert e['rule_a'] != '-', e
        else:
            assert e['rule_a'] == '-', e


SUMMARY_666 = {'l2n': '/home/koyama/data/item74/l2n/summary.txt', 'pf2ps': '/home/koyama/data/item74/pf2ps/summary.txt',
               'w2n': '/home/koyama/data/item74/w2n/summary_w2n.txt', 'p2n': '/home/koyama/data/item74/ps/summary_p2n.txt',
               'ps2pf': '/home/koyama/data/item74/ps/summary_ps2pf.txt'}


@pytest.mark.parametrize('pair', list(R.PAIRS))
def test_seed666_summaries_on_disk_hold_the_labels(pair):
    f = Path(SUMMARY_666[pair])
    if not f.is_file():
        pytest.skip('seed-666 summary not on this machine')
    rows = R.parse(f.read_text().splitlines())
    for role, lab in R.PAIRS[pair]['s666'].items():
        if lab is None:
            continue
        assert lab in rows and rows[lab]['bev'] is not None and rows[lab]['rc'] == 0, (pair, lab)
        assert rows[lab]['swapped'] == (R.N_SWAPPED if role in R.LN_ROLES else 'NA'), (pair, lab)
    assert SUMMARY_666[pair] in SCRIPT.read_text().replace('$I74/$P/summary.txt', '/home/koyama/data/item74/%s/summary.txt'
                                                           % pair).replace('$I74/w2n/summary_w2n.txt', SUMMARY_666['w2n']
                                                           ).replace('$I74/ps/summary_$P.txt',
                                                                     '/home/koyama/data/item74/ps/summary_%s.txt' % pair)
