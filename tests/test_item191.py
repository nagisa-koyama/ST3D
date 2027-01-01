"""Item 191 (experiments_md 20261003_05 §5): item 122's table and reader with the SyncBN detectors, and the reading fixed before any score. CPU, no dataset files."""
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import item122_rows as R  # noqa: E402
import item191_read as rd  # noqa: E402
import item191_rows as m  # noqa: E402
import test_item122 as T  # noqa: E402

SYNC, T4 = {666: 32428, 667: 32430, 668: 32432}, ('p64', 'l64', 'l40', 'pgt')


@pytest.fixture
def table(monkeypatch):
    """Item 122's table with item 191's detectors, put back afterwards."""
    old = dict(R.BN1_JOBS), list(R.PARTS), list(R.ROWS), dict(R.RECORDED); m.install(); yield R
    R.BN1_JOBS.clear(); R.BN1_JOBS.update(old[0]); R.PARTS[:] = old[1]; R.ROWS[:] = old[2]; R.RECORDED.clear(); R.RECORDED.update(old[3])


def test_import_leaves_item_122_alone():
    assert R.BN1_JOBS == T.DETECTORS and len(R.ROWS) == 26


def test_rows(table):
    b = [r for r in R.ROWS if r[0] == 'B']; assert {(r[1], r[2], r[3], r[7]) for r in b} == {('bn1_' + t, s, j, st) for s, j in SYNC.items() for t in T4 for st in ('none', 'target')} and len(b) == 24
    assert [(r[1], r[3], r[7]) for r in R.ROWS if r[0] == 'C'] == [('bn1_l64', 32373, 'target'), ('bn1_p64', 32373, 'target')] and all(r[3] == 32428 for r in R.ROWS if r[0] == 'K')
    assert all(r[5] == R.R13.CTL[r[1][4:]] for r in R.ROWS if r[0] != 'K') and len({R.tag(r[0], r[1], r[2], r[3], r[7]) for r in R.ROWS}) == 28
    new = {R.result_pkl(*r[:6], r[7]) for r in R.ROWS}; m_old = {R.result_pkl('B', 'bn1_' + t, s, j, 20, R.CTL[t], st) for s, j in T.DETECTORS.items() for t in T4 for st in ('none', 'target')}; assert len(new) == 28 and not new & m_old
    assert len(R.rule_a_rows(['B', 'C'])) == 13


def flat(v):
    return {t: list(v) for t in T4}


def test_word():
    one, per = flat([45, 45, 46]), flat([52, 51, 53])
    assert rd.word(flat([45, 46, 45]), one, per)['word'] == 'like one GPU' and rd.word(flat([52, 51, 53]), one, per)['word'] == 'like per-GPU BN' and rd.word(flat([48, 49, 49]), one, per)['word'] == 'undecided'
    assert rd.word(flat([40, 44, 52]), one, per)['word'] == 'undecided'                                                    # r near 1, one seed inside the per-GPU range
    s = flat([52, 51, 53]); s['pgt'] = [10, 10, 10]; w = rd.word(s, one, per); assert w['r'] > 0.75 and abs(w['r3']) < 1e-9 and w['word'] == 'undecided'      # PandarGT alone


def value(row, seed, st, job=None):
    return {('bn1_kitti', 'none'): 38.6487, ('bn1_kitti', 'target'): 59.3638}.get((row, st), 5.0 if st == 'none' else 46.0 + seed - 666)


def scores(tmp, table, spoil=None):
    T._write(tmp, value, spoil=spoil)
    for row, v, f in (('bn1_l64', 43.4629, None), ('bn1_p64', 52.42, 'rulea_Car_B.txt')):
        t = R.tag('C', row, 666, 32373, 'target')
        if f is None:
            (tmp / 'logs' / (t + '.log')).write_text(T.fake_log(bev=(v + 5, v, v - 5), ped=(9.0, 8.0, 7.0), stats=(1000, 3712, 'train')))
        else:
            lines = [ln if not ln.startswith(t) else ln.replace('%.4f /  %.4f   IoU' % (46, 23), '%.2f /  %.2f   IoU' % (v, 30.26)) for ln in (tmp / f).read_text().splitlines()]; (tmp / f).write_text('\n'.join(lines) + '\n')
    p = tmp / 'i122.json'; p.write_text(json.dumps({'units': {t: {'bn': [[6.0, 2.0]] * 3, 'bn_ada': [[45.0, 20.0]] * 3} for t in T4}})); return rd.readings(tmp, T._item113(tmp, two_ada=53.0), p)


def test_reader(table, tmp_path):
    res = scores(tmp_path, table); assert res['problems'] == {} and res['targets']['target']['sync']['l40'] == [46.0, 47.0, 48.0] and res['targets']['none']['per']['pgt'] == [6.0] * 3
    assert res['reading']['r'] == pytest.approx(6 / 8) and res['reading']['word'] == 'like one GPU' and '| Lyft-40 |' in rd.report(res)


def test_reader_gives_no_reading_when_a_row_fails(table, tmp_path):
    res = scores(tmp_path, table, spoil=(R.tag('B', 'bn1_l40', 667, 32430, 'target'), dict(stats=(500, 3712, 'train')))); assert len(res['problems']) == 1 and 'reading' not in res and 'PROBLEM' in rd.report(res)
