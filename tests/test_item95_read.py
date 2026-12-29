"""Item 95's reader (tools/analysis/item95_read.py; experiments_md 20261003_05 §5 item 95). Run from the repo root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import item95_read as m  # noqa: E402


def block(car, ped, epoch=7):
    a = lambda v: f'bev  AP:{v[0]:.4f}, {v[0]:.4f}, {v[0]:.4f}\n3d   AP:{v[1]:.4f}, {v[1]:.4f}, {v[1]:.4f}\n'  # noqa: E731
    return (f'*** Performance of EPOCH {epoch} ***\nCar AP_R40@0.70, 0.70, 0.70:\nbbox AP:1, 1, 1\n{a(car)}'
            f'Pedestrian AP_R40@0.50, 0.50, 0.50:\nbbox AP:1, 1, 1\n{a(ped)}Result is save to /x/{epoch}\n')


# cell -> seed -> ((car bev, car 3d), (ped bev, ped 3d))
BASE = {'X': {666: ((26.58, 11.14), (8.0, 5.0)), 667: ((25.85, 11.22), (9.0, 5.5))},
        'B': {666: ((26.0, 11.0), (9.0, 6.0)), 667: ((25.5, 11.0), (9.5, 6.0))},
        'T': {666: ((30.5, 13.0), (12.0, 8.0)), 667: ((30.0, 13.5), (12.5, 8.5))},
        'C': {666: ((27.0, 12.0), (11.0, 7.0)), 667: ((26.5, 12.0), (11.5, 7.0))}}
REF = {'w2n_none_31624': 26.5782, 'w2n_none_31811': 25.8466, 'p2n_none_26533': 27.3223, 'p2n_none_32124': 27.3750}


def setup(tmp_path, cells=None, pairs=('w2n', 'p2n'), x_off=0.0, skip=()):
    out = tmp_path / 'out'; out.mkdir(parents=True)
    cells = cells or BASE
    for p in pairs:
        for c, by in cells.items():
            for s, (car, ped) in by.items():
                if (p, c, s) in skip:
                    continue
                if c == 'X':
                    car = (REF['%s_none_%d' % (p, m.JOBS[p]['X'][s])] + x_off, car[1])
                (out / f'{p}_{c}_s{s}.log').write_text(block(car, ped))
    summ = tmp_path / 'summary.txt'
    summ.write_text('# item 84 raw\n' + '\n'.join('%s %.4f 1.0 0 r NA' % kv for kv in REF.items()) + '\n')
    return out, summ


def test_word_rule_sign_only_and_floor():
    assert m.word({666: 2.0, 667: 2.0}, 2.0) == 'detected (+)'
    assert m.word({666: 1.0, 667: 5.0}, 2.0) == 'detected (+), sign only'
    assert m.word({666: -2.5, 667: -2.5}, 2.0) == 'detected (-)'
    assert m.word({666: 3.0, 667: 3.0}, 3.5) == 'n.d.'          # under the Pedestrian floor
    assert m.word({666: 6.0, 667: -0.5}, 2.0) == 'n.d.'         # mixed sign
    assert m.word({666: 6.0}, 2.0) == 'not read (one seed)'


def test_verdict_needs_both_terms():
    assert m.verdict('detected (+)', 'detected (+), sign only') == 'helps'
    assert m.verdict('detected (+)', 'n.d.') == 'not shown'
    assert m.verdict('detected (-)', 'detected (-)') == 'costs'


def test_full_read_terms_and_consistent(tmp_path):
    out, summ = setup(tmp_path)
    r = m.read(out, summ)
    for p in ('w2n', 'p2n'):
        pr = r['pairs'][p]
        assert pr['problems'] == []
        d = pr['terms']['D_T Car BEV']
        assert abs(d['per'][666] - (30.5 - REF['%s_none_%d' % (p, m.JOBS[p]['X'][666])])) < 1e-6
        mt = pr['terms']['M_T Car BEV']['per']
        assert abs(mt[666] - 4.5) < 1e-6 and abs(mt[667] - 4.5) < 1e-6
        assert pr['terms']['C-T Car BEV']['word'] == 'beside'
        # Pedestrian floor is max(2, |X_666 - X_667|) per metric: BEV 1.0 -> 2, 3D 0.5 -> 2
        assert pr['floor']['Ped BEV'] == 2.0 and pr['floor']['Car BEV'] == 2.0
        assert pr['verdict']['Car BEV'] == 'helps'
        # Ped: D_T +4.0 / +3.5 detected; M_T +3.0 / +3.0 detected -> helps
        assert pr['verdict']['Ped BEV'] == 'helps'
    assert r['overall']['Car BEV'] == 'CONSISTENT (helps)'


def test_pedestrian_floor_from_seed_spread(tmp_path):
    cells = {k: dict(v) for k, v in BASE.items()}
    cells['X'] = {666: ((26.58, 11.14), (8.0, 5.0)), 667: ((25.85, 11.22), (12.0, 5.5))}   # Ped BEV spread 4.0
    out, summ = setup(tmp_path, cells=cells)
    pr = m.read(out, summ)['pairs']['w2n']
    assert abs(pr['floor']['Ped BEV'] - 4.0) < 1e-6
    # D_T Ped BEV: 12.0 - 8.0 = 4.0, 12.5 - 12.0 = 0.5 -> mean 2.25 < floor 4.0
    assert pr['terms']['D_T Ped BEV']['word'] == 'n.d.'


def test_procedure_check_blocks_the_pair_only(tmp_path):
    out, summ = setup(tmp_path, pairs=('p2n',))
    setup_w = tmp_path / 'w'; setup_w.mkdir()
    out2, _ = setup(setup_w, pairs=('w2n',), x_off=0.08)
    for f in out2.iterdir():
        (out / f.name).write_text(f.read_text())
    r = m.read(out, summ)
    assert any('rescore' in p for p in r['pairs']['w2n']['problems'])
    assert r['pairs']['w2n']['terms']['D_T Car BEV']['word'] == 'not read'
    assert r['pairs']['w2n']['verdict'] == {}
    assert r['pairs']['p2n']['problems'] == [] and r['pairs']['p2n']['verdict']['Car BEV'] == 'helps'
    assert r['overall']['Car BEV'] == 'not read'


def test_mixed_and_missing_cell(tmp_path):
    cells = {k: dict(v) for k, v in BASE.items()}
    out, summ = setup(tmp_path, cells=cells, pairs=('w2n',))
    flat = {k: dict(v) for k, v in BASE.items()}
    flat['T'] = {666: ((26.0, 11.0), (9.0, 6.0)), 667: ((25.5, 11.0), (9.5, 6.0))}   # T = B: nothing
    sub = tmp_path / 'p'; sub.mkdir()
    out2, _ = setup(sub, cells=flat, pairs=('p2n',))
    for f in out2.iterdir():
        (out / f.name).write_text(f.read_text())
    r = m.read(out, summ)
    assert r['pairs']['p2n']['verdict']['Car BEV'] == 'not shown'
    assert r['overall']['Car BEV'].startswith('MIXED')
    (out / 'p2n_C_s667.log').unlink()
    r = m.read(out, summ)
    assert any('C s667: not scored' in p for p in r['pairs']['p2n']['problems'])
    assert m.main(['x', str(out), str(summ)]) == 1
