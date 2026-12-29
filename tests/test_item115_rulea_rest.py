"""Item 115's rule-A remainder (tools/analysis/item115_rulea_rest.py; experiments_md 20261003_05 §5 item 115). CPU only.
The split scores every row the first pass left (a line cut by the cancel included) exactly once; the merge keeps the first
pass's lines, adds the parts' lines, and names any row still missing."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS / 'analysis'))
import item115_read as Q  # noqa: E402
import item115_rulea_rest as M  # noqa: E402

ROWS = [[f'i115_p64_R{k}_s666_{k}_ada', f'/storage/x{k}/result.pkl', 0, False] for k in range(7)]


def line(tag, a=80.0):
    return f'{tag:48s}   {a - 50:.2f} /  20.00   {a:.2f} /  60.00   IoU 0.5:   30.00 /  28.00   90.00 /  88.00'


DONE = '\n'.join([
    'Pandar64 (spin), 360: 184434 Car GT', 'total num of dt: 1', line(ROWS[0][0], 81.0), line(ROWS[1][0], 82.0),
    ROWS[2][0] + '   24.70 /  20.7',                                   # cut by the cancel: scored again
    f'{ROWS[3][0]:48s} (no predictions yet: /storage/x3/result.pkl)',   # scored again
])


def test_missing_rows_takes_cut_and_unscored_lines():
    assert [r[0] for r in M.missing_rows(ROWS, DONE)] == [r[0] for r in ROWS[2:]]


def test_split_covers_each_row_once():
    rest = M.missing_rows(ROWS, DONE)
    for n in (1, 2, 3, 5, 9):
        parts = M.split(rest, n)
        assert all(parts) and len(parts) == min(n, len(rest))
        flat = [r[0] for p in parts for r in p]
        assert sorted(flat) == sorted(r[0] for r in rest) and len(flat) == len(set(flat))
    assert M.split([], 4) == []


def test_merge_reads_every_row_and_keeps_the_first_pass():
    parts = ['header\n' + line(ROWS[4][0], 74.0) + '\n' + line(ROWS[2][0], 72.0),
             'total num of gt: 9\n' + line(ROWS[3][0], 73.0) + '\n' + line(ROWS[5][0], 75.0) + '\n' + line(ROWS[6][0], 76.0)
             + '\n' + line(ROWS[0][0], 10.0)]                                   # a first-pass row scored again: ignored
    text, lack = M.merge(ROWS, DONE, parts)
    assert lack == []
    got = Q.parse_rule_a(text)
    assert set(got) == {r[0] for r in ROWS}
    assert got[ROWS[0][0]]['car'] == (81.0, 60.0) and got[ROWS[1][0]]['car'] == (82.0, 60.0)
    assert got[ROWS[2][0]]['car'] == (72.0, 60.0) and got[ROWS[6][0]]['car'] == (76.0, 60.0)
    assert got[ROWS[4][0]]['car05'] == (90.0, 88.0)


def test_merge_names_a_missing_row():
    text, lack = M.merge(ROWS, DONE, [line(ROWS[2][0])])
    assert lack == [r[0] for r in ROWS[3:]]
    assert set(Q.parse_rule_a(text)) == {r[0] for r in ROWS[:3]}
