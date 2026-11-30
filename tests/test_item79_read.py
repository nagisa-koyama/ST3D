"""Item 79's reader (tools/analysis/item79_read.py; experiments_md 20261003_05 §5 item 79). Run from the repo root."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item79_read as m  # noqa: E402


def make(mask, crop, none=(79.66, 79.35), plain=(74.73, 50.55), rc=0):
    summary = {('%s_s%d' % (a, s)): dict(rc=rc, wandb='w') for a in m.ARMS for s in m.SEEDS}
    lines = ['row  as_scored  rule_A']
    for a, vals in (('none', none), ('plain', plain), ('mask', mask), ('crop', crop)):
        for s, v in zip(m.SEEDS, vals):
            lines.append('%s_s%d    24.00 /  15.00   %.2f /  50.00' % (a, s, v))
    lines.append('total num of gt: 89979')
    return summary, m.parse_protocols(lines)


def test_protocol_lines_parse_to_rule_a():
    _, car = make((70.0, 60.0), (79.0, 78.0))
    assert car['crop_s667'] == (78.0, 50.0) and car['plain_s666'] == (74.73, 50.0) and len(car) == 8


def test_words_and_share():
    s, car = make(mask=(70.0, 60.0), crop=(79.0, 78.5))
    r = m.readings(s, car, True)
    assert not r['problems']
    assert r['H']['crop']['word'] == 'removes the collapse'
    assert r['H']['mask']['word'] == 'does not'                  # 667 share (60 - 50.55) / 28.8 = 0.33
    c = r['H']['crop']['seeds'][1]
    assert c['word'] == 'level' and abs(c['share'] - (78.5 - 50.55) / (79.35 - 50.55)) < 1e-9
    s, car = make(mask=(70.0, 70.0), crop=(82.0, 79.0))
    r = m.readings(s, car, True)
    assert r['H']['mask']['word'] == 'partly' and r['H']['crop']['seeds'][0]['word'] == 'helps'


def test_gates():
    s, car = make((70.0, 60.0), (79.0, 78.0))
    assert m.readings(s, car, False)['problems']                 # crop check failed
    s, car = make((70.0, 60.0), (79.0, 78.0), none=(79.80, 79.35))
    assert any('none_s666' in p for p in m.readings(s, car, True)['problems'])
    s, car = make((70.0, 60.0), (79.0, 78.0), rc=1)
    assert m.readings(s, car, True)['problems']
    s, car = make((70.0, 60.0), (79.0, 78.0)); car.pop('crop_s667')
    assert any('crop_s667' in p for p in m.readings(s, car, True)['problems'])
    assert 'NOT READ' in m.report(car, {}, m.readings(s, car, True))
