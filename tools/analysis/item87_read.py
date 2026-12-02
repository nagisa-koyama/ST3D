"""Item 87 (experiments_md 20261003_05 §5 item 87; this session's user 2026-12-02 「進めましょう」 and 「対照に合わせる」;
design fixed before any number): the label-free test-time intensity map per range ring, the pre-declared intensity
METHOD, on the UDA-legal accumulation teacher of N->K. Rows: 27468's recipe with intensity at seeds 666 / 667, per-GPU BN
and the shared frame order of 27468 / 27804 (approved exception). Target labels score only.

    python3 analysis/item87_read.py OUTDIR NEW666|- NEW667|- [READINGS.json]

Per seed s, KITTI val moderate with the camera-FOV filter, epoch 20 (item 77's reader: Car @0.7, Pedestrian @0.5):
  X_s  the x, y, z twin's in-run evaluation (27468 / 27804);
  B_s  the with-intensity row's in-run evaluation (raw intensity);
  C_s  the same checkpoint with the per-ring map (OUTDIR/C_s<s>.log): the METHOD;
  G_s  the same checkpoint with the pooled map (OUTDIR/G_s<s>.log): analysis, beside.
Terms per seed: D = C - X (the method against its twin; the reading), M = C - B (the map alone, same checkpoint),
R = B - X (raw intensity against the twin), G - C beside. Words, for Car and Pedestrian, BEV and 3D: two seeds,
"detected" if |mean| >= max(2, floor) with one sign at both seeds, else "n.d."; one seed is not read. Floors: Car 2,
Pedestrian 2.02 (item 77's KITTI |O_666 - O_667|).
Procedure checks (else nothing is read): 27468's epoch-20 rescore through this path (OUTDIR/X_s666.log) and each new
row's raw rescore (OUTDIR/B_s<s>.log) reproduce their in-run Car BEV within 0.05. Tests: tests/test_item87_read.py.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
X_JOBS = {666: 27468, 667: 27804}
FLOOR = {'car': 2.0, 'ped': 2.02}
PC_TOL, RULE = 0.05, 2.0
TERMS = (('D', 'C', 'X', 'method against its x, y, z twin'), ('M', 'C', 'B', 'the map alone, same checkpoint'),
         ('R', 'B', 'X', 'raw intensity against the twin'), ('G-C', 'G', 'C', 'pooled map against per ring, beside'))
METRICS = (('car', 0, 'Car BEV'), ('car', 1, 'Car 3D'), ('ped', 0, 'Ped BEV'), ('ped', 1, 'Ped 3D'))


def job_logs(job, logdir=None):
    d = Path(logdir) if logdir else TOOLS / 'logs'
    return sorted(glob.glob(str(d / f'error_{job}_*.txt'))) + sorted(glob.glob(str(d / f'output_{job}_*.txt')))


def epoch_eval(paths, epoch='20'):
    ev = [e for e in i77.evaluations(i77.read_lines(paths)) if str(e['epoch']) == str(epoch) and e['car']]
    return ev[-1] if ev else None


def one_eval(path):
    if not Path(path).exists():
        return None
    ev = [e for e in i77.evaluations(i77.read_lines([str(path)])) if e['car']]
    return ev[-1] if len(ev) == 1 else None


def word(per, floor):
    v = list(per.values())
    if len(v) < 2:
        return 'not read (one seed)'
    m = sum(v) / len(v)
    one = all(x > 0 for x in v) or all(x < 0 for x in v)
    return ('detected (%s)' % ('+' if m > 0 else '-')) if abs(m) >= max(RULE, floor) and one else 'n.d.'


def read(outdir, new, logdir=None):
    """new: {seed: job or None}."""
    o = Path(outdir)
    out = dict(problems=[], new={s: j for s, j in new.items()}, rows={}, terms={})
    seeds = [s for s in (666, 667) if new.get(s)]
    if not seeds:
        out['problems'].append('no new row given')
        return out
    rows = {}
    for s in seeds:
        rows[s] = dict(X=epoch_eval(job_logs(X_JOBS[s], logdir)), B=epoch_eval(job_logs(new[s], logdir)),
                       C=one_eval(o / f'C_s{s}.log'), G=one_eval(o / f'G_s{s}.log'))
        for k, v in rows[s].items():
            if v is None:
                out['problems'].append('%s s%d: not scored' % (k, s))
        b_re = one_eval(o / f'B_s{s}.log')
        if b_re is None or rows[s]['B'] is None:
            out['problems'].append('%s raw rescore s%d: not scored' % (new[s], s))
        elif abs(b_re['car'][0] - rows[s]['B']['car'][0]) > PC_TOL:
            out['problems'].append('%s raw rescore s%d: %.4f against its in-run %.4f' % (
                new[s], s, b_re['car'][0], rows[s]['B']['car'][0]))
    x_re = one_eval(o / 'X_s666.log')
    x_in = epoch_eval(job_logs(X_JOBS[666], logdir))
    if x_re is None or x_in is None:
        out['problems'].append('27468 rescore: not scored')
    elif abs(x_re['car'][0] - x_in['car'][0]) > PC_TOL:
        out['problems'].append('27468 rescore: %.4f against its in-run %.4f' % (x_re['car'][0], x_in['car'][0]))
    out['rows'] = {'%s_s%d' % (k, s): (dict(car=v['car'], ped=v['ped']) if v else None)
                   for s in seeds for k, v in rows[s].items()}
    if any(v is None for s in seeds for v in rows[s].values()):
        return out
    for t, a, b, what in TERMS:
        for cls, idx, name in METRICS:
            if any(rows[s][a][cls] is None or rows[s][b][cls] is None for s in seeds):
                continue
            per = {s: rows[s][a][cls][idx] - rows[s][b][cls][idx] for s in seeds}
            out['terms']['%s %s' % (t, name)] = dict(
                term=t, what=what, metric=name, per=per, mean=sum(per.values()) / len(per),
                word=('not read' if out['problems'] else word(per, FLOOR[cls])) if t != 'G-C' else 'beside')
    return out


def report(r):
    L = ['item 87: test-time intensity map per ring (the method) on the legal accumulation teacher, N->K; KITTI moderate, '
         'camera-FOV filter, epoch 20; Car @0.7, Pedestrian @0.5; rows %s' % r['new']]
    if r['problems']:
        L.append('NOT READ: ' + '; '.join(r['problems']))
    f = lambda v: '%.2f / %.2f' % tuple(v) if v else 'NA'  # noqa: E731
    for k, v in r['rows'].items():
        L.append('  %-7s Car %s   Ped %s' % (k, f(v['car']) if v else 'NA', f(v['ped']) if v else 'NA'))
    last = None
    for k, e in r['terms'].items():
        if e['term'] != last:
            L.append('  %s = %s' % (e['term'], e['what']))
            last = e['term']
        L.append('    %-8s %s  mean %+.2f -> %s' % (e['metric'], '  '.join('s%d %+.2f' % (s, x) for s, x in e['per'].items()),
                                                 e['mean'], e['word']))
    return '\n'.join(L)


def main(argv):
    if len(argv) not in (4, 5):
        print(__doc__)
        return 2
    new = {666: None if argv[2] == '-' else int(argv[2]), 667: None if argv[3] == '-' else int(argv[3])}
    r = read(argv[1], new)
    print(report(r))
    if len(argv) == 5:
        Path(argv[4]).write_text(json.dumps(r, indent=1, default=str))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
