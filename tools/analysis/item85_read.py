"""Item 85 (experiments_md 20261003_05 §5 item 85; the paper session's request after a referee point, its user 2026-12-02
「10 sweepの2本目をGPUごとのBNで走らせてください」; design fixed before any number): the second seed of the 10-sweep nuScenes
control 26966 on N->K, and the two-seed term "accumulation teacher - 10 sweeps". ANALYSIS of a baseline (no target label in
training; target labels score only).

    python3 analysis/item85_read.py OUTDIR NEWJOB [READINGS.json]

OUTDIR holds the successor's logs (scripts/_item85_eval_20261202.sh): K_s666.log / K_s667.log (KITTI rescores of 26966 and of
NEWJOB at epoch 20) and W_s666.log / W_s667.log (Waymo val, as 27182). Every value is parsed with item 77's reader (Car BEV / 3D
AP_R40 at 0.7, Pedestrian at 0.5, moderate column; KITTI with the camera-FOV filter).

Reading: the KITTI values are each row's epoch-20 in-run evaluation, as 26966's 67.56 and the teachers' 73.70 / 72.68 were
recorded. Per seed t_s = teacher_s - B10_s (s666: 27468 - 26966; s667: 27804 - NEWJOB). The paper's rule: "detectable" if
|mean t| >= 2 with one sign at both seeds, else "not detectable"; Car BEV and 3D are the reading, Pedestrian is printed beside
with the same rule. Shares of the gap (oracle 80.33 - single-sweep control 35.64, the paper's three-seed mean) for the 10-sweep
mean and the teacher mean. Waymo: the two 10-sweep seeds, descriptive. Procedure checks (else nothing is read): 26966's KITTI
and Waymo rescores reproduce 67.5602 and 45.8314 (27182) within 0.05; NEWJOB's KITTI rescore reproduces its in-run value within
0.05. Tests: tests/test_item85_read.py.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
B10_666, T_666, T_667 = 26966, 27468, 27804
CONTROL, ORACLE = 35.64, 80.33
PC_TOL, RULE = 0.05, 2.0
PC_K666, PC_W666 = 67.5602, 45.8314


def job_logs(job, logdir=None):
    d = Path(logdir) if logdir else TOOLS / 'logs'
    return sorted(glob.glob(str(d / f'error_{job}_*.txt'))) + sorted(glob.glob(str(d / f'output_{job}_*.txt')))


def epoch_eval(paths, epoch='20'):
    """The last evaluation at that epoch in the given logs (None if absent): dict with car / ped (bev, 3d)."""
    ev = [e for e in i77.evaluations(i77.read_lines(paths)) if str(e['epoch']) == str(epoch) and e['car']]
    return ev[-1] if ev else None


def one_eval(path):
    ev = [e for e in i77.evaluations(i77.read_lines([path])) if e['car']]
    return ev[-1] if len(ev) == 1 else None


def word(per):
    v = list(per.values())
    if len(v) < 2:
        return 'not read (one seed)'
    m = sum(v) / len(v)
    one = all(x > 0 for x in v) or all(x < 0 for x in v)
    return ('detectable (%s)' % ('+' if m > 0 else '-')) if abs(m) >= RULE and one else 'not detectable'


def share(x):
    return (x - CONTROL) / (ORACLE - CONTROL)


def read(outdir, newjob, logdir=None):
    out = dict(problems=[], newjob=int(newjob))
    rows = {('B10', 666): epoch_eval(job_logs(B10_666, logdir)), ('B10', 667): epoch_eval(job_logs(newjob, logdir)),
            ('T', 666): epoch_eval(job_logs(T_666, logdir)), ('T', 667): epoch_eval(job_logs(T_667, logdir))}
    for k, v in rows.items():
        if v is None:
            out['problems'].append('%s s%d: no epoch-20 evaluation in its training log' % k)
    o = Path(outdir)
    k6, k7, w6, w7 = (one_eval(o / f) for f in ('K_s666.log', 'K_s667.log', 'W_s666.log', 'W_s667.log'))
    checks = [('26966 KITTI rescore', k6, PC_K666), ('26966 Waymo rescore', w6, PC_W666),
              ('%s KITTI rescore' % newjob, k7, rows[('B10', 667)]['car'][0] if rows[('B10', 667)] else None)]
    for name, ev, want in checks:
        if ev is None or want is None:
            out['problems'].append('%s: not scored' % name)
        elif abs(ev['car'][0] - want) > PC_TOL:
            out['problems'].append('%s: %.4f against %.4f (tolerance %.2f)' % (name, ev['car'][0], want, PC_TOL))
    out['waymo'] = {s: (ev['car'] if ev else None) for s, ev in ((666, w6), (667, w7))}
    if any(v is None for v in rows.values()):
        return out
    out['rows'] = {'%s_s%d' % k: dict(car=v['car'], ped=v['ped']) for k, v in rows.items()}
    terms = {}
    for cls, idx, name in (('car', 0, 'Car BEV'), ('car', 1, 'Car 3D'), ('ped', 0, 'Ped BEV'), ('ped', 1, 'Ped 3D')):
        if any(rows[k][cls] is None for k in rows):
            continue
        per = {s: rows[('T', s)][cls][idx] - rows[('B10', s)][cls][idx] for s in (666, 667)}
        terms[name] = dict(per=per, mean=sum(per.values()) / 2, word=word(per) if not out['problems'] else 'not read')
    out['terms'] = terms
    b = sum(rows[('B10', s)]['car'][0] for s in (666, 667)) / 2
    t = sum(rows[('T', s)]['car'][0] for s in (666, 667)) / 2
    out['shares'] = dict(B10_mean=b, T_mean=t, B10_share=share(b), T_share=share(t))
    return out


def report(r):
    L = ['item 85: 10-sweep nuScenes control (26966 s666, %d s667) against the accumulation teacher (27468 / 27804), N->K'
         % r['newjob'], 'KITTI moderate, camera-FOV filter, epoch 20 in-run evaluations; Car @0.7, Pedestrian @0.5']
    if r['problems']:
        L.append('NOT READ: ' + '; '.join(r['problems']))
    for k, v in r.get('rows', {}).items():
        f = lambda x: '%.2f / %.2f' % x if x else 'NA'  # noqa: E731
        L.append('  %-8s Car %s   Ped %s' % (k, f(v['car']), f(v['ped'])))
    for name, e in r.get('terms', {}).items():
        L.append('  teacher - 10 sweeps, %-7s s666 %+.2f  s667 %+.2f  mean %+.2f -> %s%s' % (
            name, e['per'][666], e['per'][667], e['mean'], e['word'], '' if name.startswith('Car') else ' (beside)'))
    if 'shares' in r:
        s = r['shares']
        L.append('  share of the gap (oracle %.2f - control %.2f): 10 sweeps %.2f -> %.1f %%, teacher %.2f -> %.1f %%' % (
            ORACLE, CONTROL, s['B10_mean'], 100 * s['B10_share'], s['T_mean'], 100 * s['T_share']))
    w = r.get('waymo', {})
    L.append('  Waymo val (descriptive), 10 sweeps Car BEV / 3D: s666 %s, s667 %s' % tuple(
        ('%.2f / %.2f' % w[s]) if w.get(s) else 'NA' for s in (666, 667)))
    return '\n'.join(L)


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__)
        return 2
    r = read(argv[1], argv[2])
    print(report(r))
    if len(argv) == 4:
        Path(argv[3]).write_text(json.dumps(r, indent=1, default=str))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
