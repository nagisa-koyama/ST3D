"""Item 85's reader (tools/analysis/item85_read.py; experiments_md 20261003_05 §5 item 85). Run from the repo root."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item85_read as m  # noqa: E402


def block(car, ped, epoch=20):
    a = lambda v: f'bev  AP:{v[0] + 5:.4f}, {v[0]:.4f}, {v[0] - 1:.4f}\n3d   AP:{v[1] + 5:.4f}, {v[1]:.4f}, {v[1] - 1:.4f}\n'  # noqa: E731
    return (f'*** Performance of EPOCH {epoch} ***\nCar AP_R40@0.70, 0.70, 0.70:\nbbox AP:1, 1, 1\n{a(car)}'
            f'Pedestrian AP_R40@0.50, 0.50, 0.50:\nbbox AP:1, 1, 1\n{a(ped)}Result is save to /x/{epoch}\n')


def setup(tmp_path, b10_667=(70.0, 40.0), k666=67.5602, w666=45.8314, k667=None):
    logs = tmp_path / 'logs'; logs.mkdir(parents=True); out = tmp_path / 'out'; out.mkdir(parents=True)
    rows = {26966: (67.5602, 36.2997), 27468: (73.7015, 46.8175), 27804: (72.6805, 41.8119), 99999: b10_667}
    for j, car in rows.items():
        (logs / f'error_{j}_x.txt').write_text(block((car[0] - 2, car[1]), (30.0, 20.0), 19) + block(car, (30.0, 20.0)))
    (out / 'K_s666.log').write_text(block((k666, 36.3), (30.0, 20.0)))
    (out / 'K_s667.log').write_text(block((b10_667[0] if k667 is None else k667, b10_667[1]), (30.0, 20.0)))
    (out / 'W_s666.log').write_text(block((w666, 22.7), (50.0, 40.0)))
    (out / 'W_s667.log').write_text(block((44.0, 21.0), (50.0, 40.0)))
    return out, logs


def test_the_paper_rule():
    assert m.word({666: 2.0, 667: 2.0}) == 'detectable (+)'
    assert m.word({666: 6.1, 667: -0.5}) == 'not detectable'
    assert m.word({666: 1.9, 667: 2.0}) == 'not detectable'
    assert m.word({666: 6.0}) == 'not read (one seed)'


def test_terms_and_shares(tmp_path):
    out, logs = setup(tmp_path)
    r = m.read(out, 99999, logdir=logs)
    assert r['problems'] == []
    car = r['terms']['Car BEV']
    assert car['per'][666] == pytest.approx(73.7015 - 67.5602) and car['per'][667] == pytest.approx(72.6805 - 70.0)
    assert car['word'] == 'detectable (+)'                              # mean +4.41, one sign
    assert r['terms']['Car 3D']['per'][666] == pytest.approx(46.8175 - 36.2997)
    assert r['shares']['T_share'] == pytest.approx(((73.7015 + 72.6805) / 2 - 35.64) / (80.33 - 35.64))
    assert r['waymo'][667] == (44.0, 21.0)
    assert 'Car BEV' in m.report(r) and '(beside)' in m.report(r)


def test_one_seed_share_matches_the_paper(tmp_path):
    assert round(100 * m.share(67.5602)) == 71 and round(100 * m.share((73.7015 + 72.6805) / 2)) == 84


def test_procedure_checks_block_the_reading(tmp_path):
    out, logs = setup(tmp_path, w666=45.90)                              # 0.069 off 27182
    r = m.read(out, 99999, logdir=logs)
    assert any('26966 Waymo rescore' in p for p in r['problems']) and r['terms']['Car BEV']['word'] == 'not read'
    out, logs = setup(tmp_path / 'b', k667=70.10)                        # rescore disagrees with the in-run value
    assert any('99999 KITTI rescore' in p for p in m.read(out, 99999, logdir=logs)['problems'])
    out, logs = setup(tmp_path / 'c')
    (logs / 'error_99999_x.txt').write_text(block((70.0, 40.0), (30.0, 20.0), 19))   # no epoch 20
    r = m.read(out, 99999, logdir=logs)
    assert 'B10 s667: no epoch-20 evaluation in its training log' in r['problems'] and 'terms' not in r
