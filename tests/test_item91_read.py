"""Item 91's reader (tools/analysis/item91_read.py; experiments_md 20261003_05 §5 item 91). Run from the repo root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item91_read as m  # noqa: E402


def block(car, ped, epoch=152):
    a = lambda v: f'bev  AP:{v[0] + 5:.4f}, {v[0]:.4f}, {v[0] - 1:.4f}\n3d   AP:{v[1] + 5:.4f}, {v[1]:.4f}, {v[1] - 1:.4f}\n'  # noqa: E731
    return (f'*** Performance of EPOCH {epoch} ***\nCar AP_R40@0.70, 0.70, 0.70:\nbbox AP:1, 1, 1\n{a(car)}'
            f'Pedestrian AP_R40@0.50, 0.50, 0.50:\nbbox AP:1, 1, 1\n{a(ped)}Result is save to /x/{epoch}\n')


def head(seed, cfg='cfg.MODEL.NAME: CenterPoint', gpus='6 (6 per GPU x 1 GPU)', fov=True):
    return (f'[t  train.py 1  INFO]  global batch size: {gpus}\n[t  train.py 1  INFO]  epochs           152\n'
            f'[t  train.py 1  INFO]  seed             {seed}\n[t  config.py 13  INFO]  {cfg}\n'
            f'[t  config.py 13  INFO]  cfg.DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: {fov}\n')


CAR = {('O', 666): 80.33, ('O', 667): 78.79, ('P', 666): 19.77, ('P', 667): 22.73, ('L', 666): 68.09,
       ('L', 667): 51.86, ('C1', 666): 58.21, ('C1', 667): 66.16, ('C1', 668): 70.82}
NEW = {'O': 90001, 'P': 90002, 'L': 90003}


def setup(tmp_path, s668=None, ped_o=(40.0, 42.0, 41.0), new_head=None, car_off=0.0):
    s668 = s668 or {'O': 79.5, 'P': 21.0, 'L': 60.0}
    logs = tmp_path / 'logs'; logs.mkdir(parents=True)
    car = dict(CAR); car.update({(k, 668): v for k, v in s668.items()})
    if car_off:
        car[('O', 666)] += car_off
    jobs = {k: dict(v) for k, v in m.JOBS.items()}
    for k in NEW:
        jobs[k][668] = NEW[k]
    for k, per in jobs.items():
        for s, j in per.items():
            ped = (ped_o[m.SEEDS.index(s)] if k == 'O' else 30.0, 20.0)
            h = head(s) if s != 668 or k == 'C1' else (new_head(k) if new_head else head(668))
            (logs / f'error_{j}_x.txt').write_text(h + block((car[(k, s)], car[(k, s)] - 10), ped, 151)
                                                   + block((car[(k, s)], car[(k, s)] - 10), ped))
    return logs


def test_words_at_three_seeds():
    assert m.car_word({666: 2.0, 667: 2.5, 668: 3.0}) == 'detected (+)'
    assert m.car_word({666: 48.3, 667: 29.1, 668: 39.0}) == 'detected, sign only (+)'
    assert m.car_word({666: 22.1, 667: 12.6, 668: -0.5}) == 'not detected'
    assert m.car_word({666: 1.9, 667: 1.9, 668: 1.9}) == 'not detected'
    assert m.car_word({666: 5.0, 667: 5.0}) == 'not read (2 seeds)'
    assert m.ped_word({666: 2.5, 667: 2.5, 668: 2.5}, 2.6) == 'n.d.'
    assert m.ped_word({666: -3.0, 667: -2.8, 668: -2.9}, 2.0) == 'detected (-)'


def test_terms_and_floor(tmp_path):
    logs = setup(tmp_path)
    r = m.read(NEW, logdir=logs)
    assert r['problems'] == []
    lp = r['terms']['L - P Car BEV']
    assert lp['per'][666] == pytest.approx(68.09 - 19.77) and lp['per'][668] == pytest.approx(60.0 - 21.0)
    assert lp['word'] == 'detected, sign only (+)'
    assert r['terms']['O - C1 Car BEV']['per'][668] == pytest.approx(79.5 - 70.82)
    assert r['terms']['C1 - P Car 3D']['word'] == 'beside'
    assert r['ped_floor'] == pytest.approx(2.0)
    assert r['terms']['O - C1 Ped BEV']['per'][666] == pytest.approx(40.0 - 30.0)
    assert 'lattice h^eq - h^lat' in m.report(r)


def test_procedure_checks_block_the_words(tmp_path):
    logs = setup(tmp_path / 'a', car_off=0.02)
    r = m.read(NEW, logdir=logs)
    assert any('O s666' in p and 'recorded' in p for p in r['problems'])
    assert r['terms']['L - P Car BEV']['word'] == 'not read'
    logs = setup(tmp_path / 'b', new_head=lambda k: head(668, cfg='cfg.MODEL.NAME: Other') if k == 'P' else head(668))
    assert any('P s668: cfg lines differ' in p for p in m.read(NEW, logdir=logs)['problems'])
    logs = setup(tmp_path / 'c', new_head=lambda k: head(667) if k == 'L' else head(668))
    assert any('L s668: seed is not 668' in p for p in m.read(NEW, logdir=logs)['problems'])
    logs = setup(tmp_path / 'd', new_head=lambda k: head(668, gpus='6 (3 per GPU x 2 GPUs)') if k == 'O' else head(668))
    assert any('O s668: not 1 GPU x 6' in p for p in m.read(NEW, logdir=logs)['problems'])
    logs = setup(tmp_path / 'e', new_head=lambda k: head(668, fov=False) if k == 'O' else head(668))
    assert any('O s668: FOV_FILTER True not logged' in p for p in m.read(NEW, logdir=logs)['problems'])


def test_missing_new_row_is_named(tmp_path):
    logs = setup(tmp_path)
    r = m.read({'O': NEW['O'], 'P': None, 'L': NEW['L']}, logdir=logs)
    assert 'P s668: no job' in r['problems']
    assert r['terms']['L - P Car BEV']['word'] == 'not read'
