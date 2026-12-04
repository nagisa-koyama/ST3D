"""Item 97 step 1 (experiments_md T05 §5 item 97): the reader of IA-SSD's W->N PB rows scored on Waymo val."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'analysis'))
import item97_read as m  # noqa: E402


def _block(wid, tag, car, ped):
    return ['wandb: Run data is saved locally in /home/koyama/code/ST3D/tools/wandb/run-20261204_210000-%s' % wid,
            '[2026-12-04 21:00:01,000  test.py 302  INFO]  eval_tag         %s' % tag,
            'Car AP_R40@0.70, 0.70, 0.70:', 'bbox AP:90.0, 90.0, 90.0',
            'bev  AP:%.4f, %.4f, %.4f' % ((car[0],) * 3), '3d   AP:%.4f, %.4f, %.4f' % ((car[1],) * 3),
            'Car AP_R40@0.70, 0.50, 0.50:', 'bbox AP:1.0, 1.0, 1.0', 'bev  AP:99.0, 99.0, 99.0', '3d   AP:99.0, 99.0, 99.0',
            'Pedestrian AP_R40@0.50, 0.50, 0.50:', 'bbox AP:1.0, 1.0, 1.0',
            'bev  AP:%.4f, %.4f, %.4f' % ((ped[0],) * 3), '3d   AP:%.4f, %.4f, %.4f' % ((ped[1],) * 3), 'tail']


def _log(vals, check=21.80):
    L = _block('chk00001', 'i97_N_O_s666_30417_check', (check, 10.3), (20.0, 15.0))
    for (k, s, j), (c, p) in zip(m.ROWS, vals):
        for r, d in ((1, 0.1), (2, -0.1)):
            L += _block('abcd%04d' % (j % 10000), 'i97_W_%s_s%d_%d_r%d' % (k, s, j, r),
                        (c[0] + d, c[1] + d), p)
    return L


def test_rows_gate_and_words():
    # O 62 / 61, C1 59.5 / 58.0 -> density +2.5 / +3.0 (detected +); C1 - P at 666 = 59.5 - 57 = +2.5 (n.d.)
    vals = [((62.0, 48.0), (40.0, 30.0)), ((61.0, 47.0), (41.0, 31.0)), ((57.0, 40.0), (30.0, 20.0)),
            ((59.5, 45.0), (35.0, 25.0)), ((58.0, 44.0), (36.0, 26.0))]
    out = m.read(_log(vals))
    assert out['problems'] == []
    assert abs(out['rows']['O_s666']['car'][0] - 62.0) < 1e-9 and abs(out['rows']['O_s666']['spread'] - 0.2) < 1e-9
    assert out['gate'] == 'passes'                       # 61.5 >= 60.92 and 47.5 >= 46.77
    assert out['terms']['density O - C1 Car BEV']['word'] == 'detected (+)'
    assert out['terms']['C1 - P Car BEV']['word'] == 'n.d.'
    assert 'flag' not in out['terms']['density O - C1 Car BEV']


def test_below_bar_flags_every_term_and_sign_only():
    vals = [((50.0, 40.0), (1, 1)), ((52.0, 41.0), (1, 1)), ((30.0, 20.0), (1, 1)), ((45.0, 35.0), (1, 1)),
            ((42.0, 33.0), (1, 1))]
    out = m.read(_log(vals))
    assert out['gate'] == 'below bar'
    assert all(v.get('flag') == 'below bar' for v in out['terms'].values())
    assert out['terms']['density O - C1 Car BEV']['word'] == 'detected, sign only (+)'   # +5 / +10: 5 apart
    assert out['terms']['C1 - P Car BEV']['word'] == 'sign only, one seed (+)'            # +15 at one seed


def test_words_at_their_boundaries():
    assert m.two_seed_word(2.0, 2.0) == 'detected (+)'
    assert m.two_seed_word(1.0, 2.98) == 'n.d.'          # mean 1.99
    assert m.two_seed_word(-1.0, 5.0) == 'n.d.'          # opposite signs
    assert m.one_seed_word(3.0) == 'sign only, one seed (+)' and m.one_seed_word(-2.99) == 'n.d.'


def test_a_missing_scoring_is_a_problem():
    vals = [((62.0, 48.0), (1, 1))] * 5
    L = _log(vals)
    cut = L.index('[2026-12-04 21:00:01,000  test.py 302  INFO]  eval_tag         i97_W_P_s666_30413_r2')
    out = m.read(L[:cut - 1] + L[cut + 15:])
    assert out['problems'] == ['P s666 (30413): a scoring is missing']


def test_procedure_check():
    vals = [((62.0, 48.0), (1, 1))] * 5
    assert m.read(_log(vals))['check']['ok'] is True
    out = m.read(_log(vals, check=21.40))                 # 0.37 below 21.77
    assert out['check']['ok'] is False and out['problems'] == ['procedure check FAILED: 21.40 against 21.77 +- 0.30']
    assert 'NOTHING OF ITEM 97 IS READ' in m.report(out)


def test_a_later_job_fills_only_missing_scorings():
    vals = [((62.0, 48.0), (1, 1))] * 5
    L = _log(vals)
    cut = L.index('[2026-12-04 21:00:01,000  test.py 302  INFO]  eval_tag         i97_W_C1_s667_30880_r1')
    first = L[:cut - 1]                                   # first job stopped before C1 s667
    later = _block('late0001', 'i97_W_C1_s667_30880_r1', (50.0, 40.0), (1, 1)) + \
        _block('late0002', 'i97_W_C1_s667_30880_r2', (52.0, 42.0), (1, 1)) + \
        _block('late0003', 'i97_W_O_s666_30417_r1', (10.0, 10.0), (1, 1))     # a duplicate tag must not replace job 1's
    stub = ['wandb: Run data is saved locally in /x/run-20261204_230000-dead0001',
            '[2026-12-04 23:00:01,000  test.py 302  INFO]  eval_tag         i97_W_C1_s667_30880_r1', 'killed']
    out = m.read(first + stub + ['=== next job ==='] + later)   # job 1 logged the tag, then hit its time limit
    assert out['problems'] == []
    assert out['rows']['C1_s667']['scorings'][0][2] == 'late0001'
    assert abs(out['rows']['C1_s667']['car'][0] - 51.0) < 1e-9
    assert abs(out['rows']['O_s666']['car'][0] - 62.0) < 1e-9
