"""Item 115 (experiments_md 20261003_05 §5 item 115): rule A for the PandaSet rows that the first CPU successor (38748,
scripts/_item115_rulea_20261208.sh, one process, 5 h limit) had not scored, split into parallel parts, then merged into the
file the reader takes ($OUT/rulea_Car.txt). Host python, standard library only. Tests: tests/test_item115_rulea_rest.py.

    python3 analysis/item115_rulea_rest.py split --rows_json ROWS --done DONE --parts N --prefix P   # writes P<k>.json
    python3 analysis/item115_rulea_rest.py merge --rows_json ROWS --out OUT DONE PART.txt ...       # exit 1 if a row lacks

A row counts as scored only if item115_read.parse_rule_a reads it (a line cut by the cancel, or "no predictions", is scored
again). The merged file is DONE as it stands, then each remaining row's line in the order of ROWS.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item115_read import parse_rule_a  # noqa: E402


def missing_rows(rows, done_text):
    """Rows of ROWS (lists [tag, result.pkl, device, cone]) that done_text does not score, in ROWS order."""
    done = parse_rule_a(done_text)
    return [r for r in rows if r[0] not in done]


def split(rows, parts):
    """Round-robin into at most `parts` non-empty parts (each row in exactly one)."""
    parts = max(1, min(parts, len(rows)))
    return [rows[k::parts] for k in range(parts)] if rows else []


def row_lines(text):
    """{tag: the row's printed line} for the lines parse_rule_a reads."""
    ok = parse_rule_a(text)
    out = {}
    for ln in text.splitlines():
        f = ln.split(None, 1)
        if f and f[0] in ok:
            out[f[0]] = ln
    return out


def merge(rows, done_text, part_texts, note=''):
    """(merged text, tags still missing). Rows DONE already scores keep DONE's line; the others take a part's line."""
    lines = {}
    for t in part_texts:
        lines.update(row_lines(t))
    done = parse_rule_a(done_text)
    rest = [r[0] for r in rows if r[0] not in done]
    out = done_text.rstrip('\n') + '\n\n' + (note or '=== rows scored in parallel parts') + '\n'
    out += ''.join(lines[t] + '\n' for t in rest if t in lines)
    return out, [t for t in rest if t not in lines]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('split'); s.add_argument('--rows_json', required=True); s.add_argument('--done', required=True)
    s.add_argument('--parts', type=int, required=True); s.add_argument('--prefix', required=True)
    g = sub.add_parser('merge'); g.add_argument('--rows_json', required=True); g.add_argument('--out', required=True)
    g.add_argument('--note', default=''); g.add_argument('done'); g.add_argument('part_txt', nargs='*')
    a = ap.parse_args()
    rows = json.load(open(a.rows_json))
    if a.cmd == 'split':
        rest = missing_rows(rows, Path(a.done).read_text(errors='replace'))
        chunks = split(rest, a.parts)
        for k, c in enumerate(chunks):
            json.dump(c, open(f'{a.prefix}{k}.json', 'w'))
        print(f'{len(rows) - len(rest)} rows scored in {a.done}; {len(rest)} rows in {len(chunks)} parts')
        return 0
    text, lack = merge(rows, Path(a.done).read_text(errors='replace'),
                       [Path(p).read_text(errors='replace') for p in a.part_txt], a.note)
    Path(a.out).write_text(text)
    print(f'merged into {a.out}; rows not scored: {lack or "none"}')
    return 1 if lack else 0


if __name__ == '__main__':
    sys.exit(main())
