"""Item 72's KITTI third-seed reader (tools/analysis/item72_seed668_read.py; experiments_md 20261003_05 §5 item 72)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import item72_seed668_read as m  # noqa: E402
from test_item91_read import block, head  # noqa: E402

CAR = {('Oi', 666): 81.10, ('Oi', 667): 80.15, ('IM', 666): 74.38, ('IM', 667): 61.11}


def setup(tmp_path, s668=(80.0, 70.0), head668=None, off=0.0):
    logs = tmp_path / 'logs'; logs.mkdir(parents=True)
    car = dict(CAR); car[('Oi', 668)], car[('IM', 668)] = s668
    car[('IM', 667)] += off
    for k, per in m.JOBS.items():
        for s, j in per.items():
            ped = (50.0 + (s - 666), 40.0) if k == 'Oi' else (5.0, 3.0)
            h = (head668(k) if head668 else head(668)) if s == 668 else head(s)
            (logs / f'error_{j}_x.txt').write_text(h + block((car[(k, s)], car[(k, s)] - 10), ped))
    return logs


def test_three_seed_term_and_words(tmp_path):
    r = m.read(logdir=setup(tmp_path))
    assert r['problems'] == []
    t = r['terms']['O^i - IM Car BEV']
    assert t['per'][666] == pytest.approx(6.72) and t['per'][667] == pytest.approx(19.04) and t['per'][668] == pytest.approx(10.0)
    assert t['word'] == 'detected, sign only (+)'
    assert r['ped_floor'] == pytest.approx(2.0)
    assert r['terms']['O^i - IM Ped BEV']['word'] == 'detected (+)'
    assert r['terms']['O^i - IM Car 3D']['word'] == 'beside'


def test_a_reversed_third_seed_is_not_detected(tmp_path):
    r = m.read(logdir=setup(tmp_path, s668=(70.0, 71.0)))
    assert r['terms']['O^i - IM Car BEV']['word'] == 'not detected'


def test_procedure_checks(tmp_path):
    r = m.read(logdir=setup(tmp_path / 'a', off=0.02))
    assert any('IM s667' in p for p in r['problems']) and r['terms']['O^i - IM Car BEV']['word'] == 'not read'
    r = m.read(logdir=setup(tmp_path / 'b', head668=lambda k: head(666) if k == 'IM' else head(668)))
    assert any('IM s668: seed is not 668' in p for p in r['problems'])
