"""Item 91 (experiments_md 20261003_05 §5 item 91; paper session's referee round 6, M1; this session's user approved
2026-12-02; reading fixed before any row): KITTI's third seed, 668, for the lattice and density terms.

    python3 analysis/item91_read.py NEW_O NEW_P NEW_L [READINGS.json]

Rows (in-run evaluation at epoch 152, KITTI val moderate with the camera-FOV filter; item 77's parser: Car @0.7,
Pedestrian @0.5):
  O  26843 / 31817 / NEW_O     P (h^lat) 32283 / 32284 / NEW_P
  L  32289 / 32290 / NEW_L     C1 (h^den) 31414 / 31948 / 32099
Terms per seed: L - P (lattice), O - C1 (density), C1 - P. Car: three seeds, "detected" if |mean| >= 2 with one sign at
all three, "detected, sign only" when the terms also differ by more than 3, else "not detected". Pedestrian beside:
|mean| >= max(2, floor) with one sign at all three, floor = range of the three O Pedestrian BEV values.
Procedure checks (else no word): each existing row's Car BEV reproduces its recorded value within 0.01; each new row's
log shows the twin's cfg.* lines (analysis/item91_checks.py), 1 GPU x 6, 152 epochs, seed 668 and FOV_FILTER True.
Tests: tests/test_item91_read.py.
"""
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
SEEDS = (666, 667, 668)
JOBS = {'O': {666: 26843, 667: 31817}, 'P': {666: 32283, 667: 32284}, 'L': {666: 32289, 667: 32290},
        'C1': {666: 31414, 667: 31948, 668: 32099}}
RECORDED = {('O', 666): 80.33, ('O', 667): 78.79, ('P', 666): 19.77, ('P', 667): 22.73, ('L', 666): 68.09,
            ('L', 667): 51.86, ('C1', 666): 58.21, ('C1', 667): 66.16, ('C1', 668): 70.82}
TWIN = {'O': 31817, 'P': 32284, 'L': 32290}
TERMS = (('L - P', 'L', 'P', 'lattice h^eq - h^lat'), ('O - C1', 'O', 'C1', 'density O - h^den'),
         ('C1 - P', 'C1', 'P', 'h^den - h^lat'))
GATE, RULE, SPREAD = 0.01, 2.0, 3.0


def job_logs(job, logdir=None):
    d = Path(logdir) if logdir else TOOLS / 'logs'
    return sorted(glob.glob(str(d / f'error_{job}_*.txt'))) + sorted(glob.glob(str(d / f'output_{job}_*.txt')))


def text_of(paths):
    return '\n'.join(open(p, errors='replace').read().replace('\r', '\n') for p in paths)


def epoch_eval(paths, epoch='152'):
    ev = [e for e in i77.evaluations(i77.read_lines(paths)) if str(e['epoch']) == str(epoch) and e['car']]
    return ev[-1] if ev else None


def cfg_lines(text):
    return sorted(m.group(1).rstrip() for m in re.finditer(r'INFO\]\s+(cfg\.\S+: .*)$', text, re.M)
                  if not m.group(1).startswith(('cfg.ROOT_DIR:', 'cfg.LOCAL_RANK:')))


def new_row_problems(key, text, twin_text):
    p = []
    if not text:
        return ['%s s668: no log' % key]
    if cfg_lines(text) != cfg_lines(twin_text):
        p.append('%s s668: cfg lines differ from %d' % (key, TWIN[key]))
    if not re.search(r'global batch size: 6 \(6 per GPU x 1 GPU\)', text):
        p.append('%s s668: not 1 GPU x 6' % key)
    if not re.search(r'INFO\]\s+epochs\s+152\b', text):
        p.append('%s s668: not 152 epochs' % key)
    if not re.search(r'INFO\]\s+seed\s+668\b', text):
        p.append('%s s668: seed is not 668' % key)
    if not re.search(r'FOV_FILTER: True', text):
        p.append('%s s668: FOV_FILTER True not logged' % key)
    return p


def car_word(per):
    v = list(per.values())
    if len(v) < 3:
        return 'not read (%d seeds)' % len(v)
    m = sum(v) / 3
    if abs(m) >= RULE and (all(x > 0 for x in v) or all(x < 0 for x in v)):
        s = '+' if m > 0 else '-'
        return 'detected, sign only (%s)' % s if max(v) - min(v) > SPREAD else 'detected (%s)' % s
    return 'not detected'


def ped_word(per, floor):
    v = list(per.values())
    if len(v) < 3:
        return 'not read (%d seeds)' % len(v)
    m = sum(v) / 3
    one = all(x > 0 for x in v) or all(x < 0 for x in v)
    return ('detected (%s)' % ('+' if m > 0 else '-')) if abs(m) >= max(RULE, floor) and one else 'n.d.'


def read(new, logdir=None):
    """new: {'O': job, 'P': job, 'L': job} (None if not yet run)."""
    jobs = {k: dict(v) for k, v in JOBS.items()}
    for k in ('O', 'P', 'L'):
        if new.get(k):
            jobs[k][668] = new[k]
    out = dict(problems=[], jobs=jobs, rows={}, terms={})
    rows = {}
    for k, per in jobs.items():
        for s in SEEDS:
            if s not in per:
                out['problems'].append('%s s%d: no job' % (k, s))
                continue
            paths = job_logs(per[s], logdir)
            e = epoch_eval(paths)
            if e is None:
                out['problems'].append('%s s%d (%d): no epoch-152 evaluation' % (k, s, per[s]))
                continue
            rows[(k, s)] = e
            out['rows']['%s_s%d' % (k, s)] = dict(job=per[s], car=e['car'], ped=e['ped'])
            rec = RECORDED.get((k, s))
            if rec is not None and abs(e['car'][0] - rec) > GATE:
                out['problems'].append('%s s%d: Car BEV %.4f against recorded %.2f' % (k, s, e['car'][0], rec))
            if s == 668 and k in TWIN:
                out['problems'] += new_row_problems(k, text_of(paths), text_of(job_logs(TWIN[k], logdir)))
    floor = None
    if all(('O', s) in rows and rows[('O', s)]['ped'] for s in SEEDS):
        o = [rows[('O', s)]['ped'][0] for s in SEEDS]
        floor = max(o) - min(o)
    out['ped_floor'] = floor
    for name, a, b, what in TERMS:
        for cls, idx, metric in (('car', 0, 'Car BEV'), ('car', 1, 'Car 3D'), ('ped', 0, 'Ped BEV'), ('ped', 1, 'Ped 3D')):
            per = {s: rows[(a, s)][cls][idx] - rows[(b, s)][cls][idx] for s in SEEDS
                   if (a, s) in rows and (b, s) in rows and rows[(a, s)][cls] and rows[(b, s)][cls]}
            if not per:
                continue
            if out['problems']:
                w = 'not read'
            elif metric == 'Car BEV':
                w = car_word(per)
            elif metric == 'Ped BEV':
                w = ped_word(per, floor if floor is not None else 0.0)
            else:
                w = 'beside'
            v = list(per.values())
            out['terms']['%s %s' % (name, metric)] = dict(term=name, what=what, metric=metric, per=per,
                                                          mean=sum(v) / len(v), range=max(v) - min(v), word=w)
    return out


def report(r):
    L = ['item 91: KITTI third seed (668) for the lattice and density terms; KITTI val moderate, camera-FOV filter, '
         'epoch 152; Car @0.7, Pedestrian @0.5']
    if r['problems']:
        L.append('NOT READ: ' + '; '.join(r['problems']))
    f = lambda v: '%.2f / %.2f' % tuple(v) if v else 'NA'  # noqa: E731
    for k, v in r['rows'].items():
        L.append('  %-7s %-6s Car %s   Ped %s' % (k, v['job'], f(v['car']), f(v['ped'])))
    if r.get('ped_floor') is not None:
        L.append('  Pedestrian floor (range of the three O values): %.2f' % r['ped_floor'])
    last = None
    for k, e in r['terms'].items():
        if e['term'] != last:
            L.append('  %s (%s)' % (e['term'], e['what']))
            last = e['term']
        L.append('    %-8s %s  mean %+.2f, range %.2f -> %s' % (
            e['metric'], '  '.join('s%d %+.2f' % (s, x) for s, x in e['per'].items()), e['mean'], e['range'], e['word']))
    return '\n'.join(L)


def main(argv):
    if len(argv) not in (4, 5):
        print(__doc__)
        return 2
    new = {k: (None if a == '-' else int(a)) for k, a in zip(('O', 'P', 'L'), argv[1:4])}
    r = read(new)
    print(report(r))
    if len(argv) == 5:
        Path(argv[4]).write_text(json.dumps(r, indent=1, default=str))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
