"""Item 87's reader (tools/analysis/item87_read.py; experiments_md 20261003_05 §5 item 87). Run from the repo root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item87_read as m  # noqa: E402


def block(car, ped, epoch=20):
    a = lambda v: f'bev  AP:{v[0] + 5:.4f}, {v[0]:.4f}, {v[0] - 1:.4f}\n3d   AP:{v[1] + 5:.4f}, {v[1]:.4f}, {v[1] - 1:.4f}\n'  # noqa: E731
    return (f'*** Performance of EPOCH {epoch} ***\nCar AP_R40@0.70, 0.70, 0.70:\nbbox AP:1, 1, 1\n{a(car)}'
            f'Pedestrian AP_R40@0.50, 0.50, 0.50:\nbbox AP:1, 1, 1\n{a(ped)}Result is save to /x/{epoch}\n')


X = {666: ((73.70, 46.82), (40.0, 33.0)), 667: ((72.68, 41.81), (38.0, 31.0))}
B = {666: ((72.0, 48.0), (41.0, 34.0)), 667: ((71.0, 44.0), (39.0, 32.0))}
C = {666: ((75.0, 50.0), (46.0, 38.0)), 667: ((74.0, 46.0), (44.0, 36.0))}


def setup(tmp_path, c=C, b_re_off=0.0, x_re_off=0.0, seeds=(666, 667)):
    logs = tmp_path / 'logs'; logs.mkdir(parents=True); out = tmp_path / 'out'; out.mkdir(parents=True)
    new = {666: 90001, 667: 90002}
    for s in (666, 667):
        (logs / f'error_{m.X_JOBS[s]}_x.txt').write_text(block((X[s][0][0] - 3, 1.0), X[s][1], 19) + block(*X[s]))
    for s in seeds:
        (logs / f'error_{new[s]}_x.txt').write_text(block(*B[s]))
        (out / f'B_s{s}.log').write_text(block((B[s][0][0] + b_re_off, B[s][0][1]), B[s][1]))
        (out / f'C_s{s}.log').write_text(block(*c[s]))
        (out / f'G_s{s}.log').write_text(block((c[s][0][0] + 0.5, c[s][0][1]), c[s][1]))
    (out / 'X_s666.log').write_text(block((X[666][0][0] + x_re_off, X[666][0][1]), X[666][1]))
    return out, logs, {s: (new[s] if s in seeds else None) for s in (666, 667)}


def test_rule_with_floors():
    assert m.word({666: 2.02, 667: 2.02}, 2.02) == 'detected (+)'
    assert m.word({666: 2.01, 667: 2.01}, 2.02) == 'n.d.'
    assert m.word({666: -3.0, 667: -2.5}, 2.0) == 'detected (-)'
    assert m.word({666: 6.0, 667: -0.5}, 2.0) == 'n.d.'
    assert m.word({666: 6.0}, 2.0) == 'not read (one seed)'


def test_terms_against_the_twin_and_the_raw_checkpoint(tmp_path):
    out, logs, new = setup(tmp_path)
    r = m.read(out, new, logdir=logs)
    assert r['problems'] == []
    d = r['terms']['D Ped BEV']
    assert d['per'][666] == pytest.approx(46.0 - 40.0) and d['per'][667] == pytest.approx(44.0 - 38.0)
    assert d['word'] == 'detected (+)'
    assert r['terms']['M Car BEV']['per'][666] == pytest.approx(75.0 - 72.0)
    assert r['terms']['R Car BEV']['per'][667] == pytest.approx(71.0 - 72.68)
    assert r['terms']['D Car BEV']['word'] == 'n.d.'                        # +1.30 / +1.32 under 2
    assert r['terms']['G-C Car BEV']['word'] == 'beside'
    assert 'D = method against' in m.report(r)


def test_the_twin_is_read_at_epoch_20_not_the_last_block(tmp_path):
    out, logs, new = setup(tmp_path)
    (logs / f'error_{m.X_JOBS[666]}_x.txt').write_text(block(*X[666]) + block((10.0, 1.0), (1.0, 1.0), 19))
    r = m.read(out, new, logdir=logs)
    assert r['rows']['X_s666']['car'] == pytest.approx(X[666][0])


def test_procedure_checks_block_the_words(tmp_path):
    out, logs, new = setup(tmp_path, b_re_off=0.06)
    r = m.read(out, new, logdir=logs)
    assert any('raw rescore s666' in p for p in r['problems']) and r['terms']['D Ped BEV']['word'] == 'not read'
    out, logs, new = setup(tmp_path / 'b', x_re_off=-0.06)
    assert any('27468 rescore' in p for p in m.read(out, new, logdir=logs)['problems'])


def test_one_seed_is_not_read_and_missing_logs_are_named(tmp_path):
    out, logs, new = setup(tmp_path, seeds=(666,))
    r = m.read(out, new, logdir=logs)
    assert r['problems'] == [] and r['terms']['D Ped BEV']['word'] == 'not read (one seed)'
    (out / 'C_s666.log').unlink()
    r = m.read(out, new, logdir=logs)
    assert 'C s666: not scored' in r['problems'] and r['terms'] == {}
