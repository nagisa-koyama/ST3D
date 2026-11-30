"""Item 80's reader (tools/analysis/item80_read.py; experiments_md 20261003_05 §5 item 80). Run from the repo root."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item80_read as m  # noqa: E402


def make(none=(79.0, 79.5), cone=(82.0, 82.0), plain=(70.0, 60.0), conecrop=(80.0, 80.0), pc=79.66, rc=0, nb='13'):
    summary = {'pc_none': dict(rc=rc, wandb='w', bncone='NA')}
    lines = ['row  as_scored  rule_A', 'pc_none   24.00 /  15.00   %.2f /  60.00' % pc]
    for a, vals in (('none', none), ('plain', plain), ('cone', cone), ('conecrop', conecrop)):
        for s, v in zip(m.SEEDS, vals):
            summary['%s_s%d' % (a, s)] = dict(rc=rc, wandb='w', bncone=nb)
            lines.append('%s_s%d    24.00 /  15.00   %.2f /  50.00' % (a, s, v))
    return summary, m.parse_protocols(lines + ['total num of gt: 89979'])


def test_parse_and_words():
    s, car = make()
    assert car['pc_none'] == (79.66, 60.0) and car['conecrop_s667'] == (80.0, 50.0) and len(car) == 9
    r = m.readings(s, car)
    assert not r['problems']
    assert r['H']['H_cone']['word'] == 'helps'                  # +3.0 / +2.5
    assert r['H']['H_gain']['word'] == 'helps'                  # +2.34 / +2.65 against 79.66 / 79.35
    assert abs(r['H']['H_train']['seeds'][666] - (79.0 - 79.66)) < 1e-9 and r['H']['H_train']['word'] == 'level'


def test_mixed_and_hurts():
    s, car = make(none=(79.0, 79.0), cone=(70.0, 80.0))
    r = m.readings(s, car)
    assert r['H']['H_cone']['word'] == 'mixed' and r['H']['H_gain']['seeds'][666] < -2
    s, car = make(none=(79.0, 79.0), cone=(60.0, 50.0))
    assert m.readings(s, car)['H']['H_cone']['word'] == 'hurts'


def test_gates():
    s, car = make(pc=79.80)
    assert any('procedure' in p for p in m.readings(s, car)['problems'])
    s, car = make(nb='NA')
    assert any('ConeBatchNorm2d' in p for p in m.readings(s, car)['problems'])
    s, car = make(rc=1)
    assert m.readings(s, car)['problems']
    s, car = make(); car.pop('cone_s667')
    r = m.readings(s, car)
    assert any('cone_s667' in p for p in r['problems']) and 'NOT READ' in m.report(car, {}, r)
