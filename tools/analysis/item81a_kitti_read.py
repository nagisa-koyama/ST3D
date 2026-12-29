"""Item 81a-K (experiments_md 20261003_05 §5 item 81, KITTI's cut evaluation; the user 2026-12-02 「2 and 3」; design fixed
before any number): KITTI's background row under Car's matched-cut rule, for Car and Pedestrian, at both seeds.

    python3 analysis/item81a_kitti_read.py SPECS.json OUTDIR

SPECS.json: [[label, key, seed, log_eval path], ...] written by scripts/_item81a_kitti_bgcut_20261202.sh. Each evaluation is
parsed with item 77's reader (`item77_pedestrian.evaluations`: Car BEV / 3D at 0.7 and Pedestrian at 0.5, KITTI's moderate
column), and the rule is item 81's (`item81_pedestrian.matched_cut`: R9_cut - O_cut >= 2 -> dropped at that seed). The row
stands on KITTI only if it is kept at both seeds. Procedure check first: O at seed 666 on the uncut val reproduces 80.33
(Table S1) within 0.05, or nothing is read. Tests: tests/test_item81a_kitti_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402
import item81_pedestrian as i81  # noqa: E402

PROC_KEY, PROC_SEED, PROC_VALUE, PROC_TOL = 'O_plain', 666, 80.33, 0.05


def rows_from_logs(specs):
    rows = []
    for label, key, seed, log in specs:
        ev = i77.evaluations(i77.read_lines([log]))
        r = dict(target='KITTI', key=key, seed=int(seed), row=label, log=str(log))
        if len(ev) != 1 or not ev[0]['car'] or not ev[0]['ped']:
            r['status'] = 'evaluation not found (%d blocks)' % len(ev)
        else:
            r.update(status='ok', car=ev[0]['car'], ped=ev[0]['ped'], result_dir=ev[0]['result_dir'])
        rows.append(r)
    return rows


def car_view(rows):
    """The same rows with Car in the slot item 81's rule reads."""
    return [dict(r, ped=r['car']) if r.get('status') == 'ok' else r for r in rows]


def verdict(per_seed):
    """'kept at both seeds' / 'dropped at sNNN' / 'not read' from matched_cut's {seed: (o, r9, d, word)}."""
    if set(per_seed) != {666, 667}:
        return 'not read (a seed is missing)'
    dropped = [s for s, v in sorted(per_seed.items()) if v[3] == 'dropped']
    return 'kept at both seeds: the background row stands' if not dropped else \
        'dropped at %s: the background row is dropped' % ', '.join('s%d' % s for s in dropped)


def read(rows):
    proc = [r for r in rows if r['key'] == PROC_KEY and r['seed'] == PROC_SEED]
    out = dict(proc=None, car=None, ped=None)
    if not proc or proc[0].get('status') != 'ok':
        out['proc'] = 'procedure check NOT READ'
        return out
    v = proc[0]['car'][0]
    out['proc_value'] = v
    if abs(v - PROC_VALUE) > PROC_TOL:
        out['proc'] = 'procedure check FAILED: %.4f vs %.2f' % (v, PROC_VALUE)
        return out
    out['proc'] = 'procedure check passed: %.4f vs %.2f' % (v, PROC_VALUE)
    cut = [r for r in rows if r['key'] in ('O_cut', 'R9_cut')]
    out['car'] = i81.matched_cut(car_view(cut)).get('KITTI', {})
    out['ped'] = i81.matched_cut(cut).get('KITTI', {})
    return out


def report(rows, res):
    lines = ['item 81a-K: KITTI val with the points outside every GT box (+0.25 m) kept at 1/2 (R9\'s training cut); '
             'moderate column, camera-FOV filter', '', res['proc'], '']
    for r in rows:
        if r.get('status') == 'ok':
            lines.append('  %-8s s%d  Car %6.2f / %6.2f   Ped %6.2f / %6.2f   %s' % (
                r['key'], r['seed'], r['car'][0], r['car'][1], r['ped'][0], r['ped'][1], r['result_dir']))
        else:
            lines.append('  %-8s s%d  %s' % (r['key'], r['seed'], r['status']))
    for name, per in (('Car (BEV, IoU 0.7)', res['car']), ('Pedestrian (BEV, IoU 0.5)', res['ped'])):
        if per is None:
            continue
        lines += ['', 'MATCHED CUT, %s: R9_cut - O_cut >= 2 -> dropped' % name]
        for s, (o, r9, d, w) in sorted(per.items()):
            lines.append('  s%d  O_cut %6.2f  R9_cut %6.2f  d %+.2f  -> %s' % (s, o, r9, d, w))
        lines.append('  KITTI: ' + verdict(per))
    return '\n'.join(lines)


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    specs, outdir = json.load(open(argv[1])), Path(argv[2])
    rows = rows_from_logs(specs)
    res = read(rows)
    text = report(rows, res)
    (outdir / 'item81a_kitti_rows.json').write_text(json.dumps(dict(rows=rows, result={
        k: ({str(s): v for s, v in x.items()} if isinstance(x, dict) else x) for k, x in res.items()}), indent=1,
        default=str))
    (outdir / 'item81a_kitti_read.txt').write_text(text + '\n')
    print(text)
    return 0 if res['proc'].startswith('procedure check passed') else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
