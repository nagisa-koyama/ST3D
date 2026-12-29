"""Item 97, step 1 (experiments_md 20261003_05 §5 item 97; design fixed before any number): IA-SSD's W->N rows of rule PB
scored on Waymo val, read as Waymo factor-swap terms. Reads the evaluation job's error log only (host python is enough).

    python3 analysis/item97_read.py JOB[,JOB...] [OUT_DIR]

Several jobs (comma-separated) are read in the order given; a tag found in an earlier job's log is never replaced by a later
one (a later job only fills scorings the earlier ones lack, e.g. after a time limit).

- Per scoring (eval tag i97_W_<row>_s<seed>_<job>_r<1|2>): Car BEV / 3D AP_R40 at IoU 0.7 and Pedestrian BEV / 3D at IoU
  0.5, Waymo val, KITTI metric, all objects (the three columns are equal; the first is taken). A row's value is the mean of
  its two scorings; their difference is printed.
- Gate (20261011_07 §3, unchanged): the oracle O is sound if its Car BEV >= 60.92 AND 3D >= 46.77 (CenterPoint's Waymo
  oracle 26398 minus 5), judged on the two-seed mean. Below the bar, every term is still printed and flagged "below bar".
- Terms, Car BEV (3D beside): density O - C1 at seeds 666 / 667 (two-seed rule: detected if the mean is >= 2 AP with one
  sign at both seeds; only the sign if the seeds differ by more than 3 AP; otherwise n.d.); C1 - P (h^den - h^lat) and
  O - P at seed 666 only (one-seed rule: detected if |term| >= 3 AP; otherwise n.d.; O - P beside, no word).
- Beside, never deciding: CenterPoint's Waymo terms (item 82's read, Table S1), and Pedestrian (no word).
- Procedure check (read first): O 30417 rescored on nuScenes val with its own PB config (tag i97_N_O_s666_30417_check) must
  land within 0.30 AP Car BEV of its recorded mean 21.77 (scorings 21.70 / 21.84, 20261024_05 §10.5). If it fails, the
  report says so and no term is read.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
BAR = (60.92, 46.77)
CHECK = ('i97_N_O_s666_30417_check', 21.77, 0.30)
ROWS = [('O', 666, 30417), ('O', 667, 30882), ('P', 666, 30413), ('C1', 666, 30415), ('C1', 667, 30880)]
CP = {'density O - C1': (7.85, 6.70), 'C1 - P': (38.18, 48.64), 'L - P': (35.80, 44.03)}   # item 82's Waymo cells


def blocks(lines):
    """{eval_tag: {'car': (bev, 3d), 'ped': (bev, 3d), 'wandb': id}} from test.py's error log; the first AP block after
    each `eval_tag` argument line belongs to that tag."""
    res, tag, wid = {}, None, None
    for i, l in enumerate(lines):
        m = re.search(r'Run data is saved locally in \S*run-\d{8}_\d{6}-([a-z0-9]{8})', l)
        if m:
            wid, tag = m.group(1), None
            continue
        m = re.search(r'test\.py \d+ +INFO\] +eval_tag +(\S+)\s*$', l)
        if m:
            tag = m.group(1)
            res.setdefault(tag, {'wandb': wid})
            continue
        if tag is None or i + 3 >= len(lines):
            continue
        s = l.strip()
        for key, hdr in (('car', 'Car AP_R40@0.70, 0.70, 0.70:'), ('ped', 'Pedestrian AP_R40@0.50, 0.50, 0.50:')):
            if s.endswith(hdr) and key not in res[tag]:
                res[tag][key] = (float(lines[i + 2].split(':')[-1].split(',')[0]),
                                 float(lines[i + 3].split(':')[-1].split(',')[0]))
                if key == 'car':
                    res[tag]['wandb'] = wid       # the run that produced the values (a timed-out run may have logged the tag)
    return res


def two_seed_word(a, b):
    mean = (a + b) / 2
    if abs(mean) >= 2 and a * b > 0:
        return 'detected, sign only (%s)' % ('+' if mean > 0 else '-') if abs(a - b) > 3 else 'detected (%s)' % (
            '+' if mean > 0 else '-')
    return 'n.d.'


def one_seed_word(v):
    return 'sign only, one seed (%s)' % ('+' if v > 0 else '-') if abs(v) >= 3 else 'n.d.'


def read(lines):
    B = blocks(lines)
    rows, problems = {}, []
    for k, s, j in ROWS:
        sc = [B.get('i97_W_%s_s%d_%d_r%d' % (k, s, j, r)) for r in (1, 2)]
        if any(x is None or 'car' not in x or 'ped' not in x for x in sc):
            problems.append('%s s%d (%d): a scoring is missing' % (k, s, j))
            continue
        rows[(k, s)] = dict(job=j, scorings=[(x['car'], x['ped'], x['wandb']) for x in sc],
                            car=tuple((sc[0]['car'][m] + sc[1]['car'][m]) / 2 for m in (0, 1)),
                            ped=tuple((sc[0]['ped'][m] + sc[1]['ped'][m]) / 2 for m in (0, 1)),
                            spread=abs(sc[0]['car'][0] - sc[1]['car'][0]))
    out = dict(rows={'%s_s%d' % k: v for k, v in rows.items()}, problems=problems)
    c = B.get(CHECK[0])
    if c is None or 'car' not in c:
        problems.append('procedure check %s is missing' % CHECK[0])
        out['check'] = 'missing'
    else:
        out['check'] = dict(car=c['car'], wandb=c['wandb'], ok=abs(c['car'][0] - CHECK[1]) <= CHECK[2])
        if not out['check']['ok']:
            problems.append('procedure check FAILED: %.2f against %.2f +- %.2f' % (c['car'][0], CHECK[1], CHECK[2]))
    if ('O', 666) in rows and ('O', 667) in rows:
        o = [sum(rows[('O', s)]['car'][m] for s in (666, 667)) / 2 for m in (0, 1)]
        out['oracle_mean'] = o
        out['gate'] = 'passes' if o[0] >= BAR[0] and o[1] >= BAR[1] else 'below bar'
    t = {}
    if all(k in rows for k in (('O', 666), ('O', 667), ('C1', 666), ('C1', 667))):
        for m, name in ((0, 'BEV'), (1, '3D')):
            a = rows[('O', 666)]['car'][m] - rows[('C1', 666)]['car'][m]
            b = rows[('O', 667)]['car'][m] - rows[('C1', 667)]['car'][m]
            t['density O - C1 Car %s' % name] = dict(per={'666': a, '667': b}, mean=(a + b) / 2,
                                                     word=two_seed_word(a, b) if m == 0 else 'beside')
        a = rows[('O', 666)]['ped'][0] - rows[('C1', 666)]['ped'][0]
        b = rows[('O', 667)]['ped'][0] - rows[('C1', 667)]['ped'][0]
        t['density O - C1 Ped BEV'] = dict(per={'666': a, '667': b}, mean=(a + b) / 2, word='beside')
    if ('P', 666) in rows and ('C1', 666) in rows and ('O', 666) in rows:
        for m, name in ((0, 'BEV'), (1, '3D')):
            v = rows[('C1', 666)]['car'][m] - rows[('P', 666)]['car'][m]
            t['C1 - P Car %s' % name] = dict(per={'666': v}, mean=v, word=one_seed_word(v) if m == 0 else 'beside')
            v = rows[('O', 666)]['car'][m] - rows[('P', 666)]['car'][m]
            t['O - P Car %s' % name] = dict(per={'666': v}, mean=v, word='beside')
    if out.get('gate') == 'below bar':
        for v in t.values():
            v['flag'] = 'below bar'
    out['terms'] = t
    return out


def report(out):
    L = ['item 97 step 1: IA-SSD W->N PB rows on Waymo val (KITTI metric, all objects); Car AP_R40 @0.7, Ped @0.5; '
         'each row = mean of two scorings', '']
    for p in out['problems']:
        L.append('PROBLEM ' + p)
    if isinstance(out.get('check'), dict):
        c = out['check']
        L.append('procedure check: O 30417 on nuScenes val Car %.2f / %.2f (recorded %.2f, tolerance %.2f): %s   W&B %s' % (
            c['car'][0], c['car'][1], CHECK[1], CHECK[2], 'PASSES' if c['ok'] else 'FAILS', c['wandb']))
    if out['problems']:
        L.append('NOTHING OF ITEM 97 IS READ until the problems above are resolved.')
    for k, v in out['rows'].items():
        L.append('  %-8s job %d  Car %.2f / %.2f   Ped %.2f / %.2f   scorings Car BEV %s (spread %.2f)   W&B %s' % (
            k, v['job'], v['car'][0], v['car'][1], v['ped'][0], v['ped'][1],
            ' / '.join('%.2f' % s[0][0] for s in v['scorings']), v['spread'], ', '.join(str(s[2]) for s in v['scorings'])))
    if 'oracle_mean' in out:
        L.append('')
        L.append('oracle O, two-seed mean Car %.2f / %.2f against the bar %.2f / %.2f: %s' % (
            out['oracle_mean'][0], out['oracle_mean'][1], BAR[0], BAR[1], out['gate'].upper()))
    L.append('')
    for name, v in out['terms'].items():
        L.append('  %-26s %s  mean %+.2f -> %s%s' % (name, '  '.join('s%s %+.2f' % kv for kv in v['per'].items()),
                                                   v['mean'], v['word'], ('  [%s]' % v['flag']) if v.get('flag') else ''))
    L.append('')
    L.append('beside, CenterPoint on Waymo (item 82 / Table S1, Car BEV s666 / s667): ' + '; '.join(
        '%s %+.2f / %+.2f' % (k, a, b) for k, (a, b) in CP.items()))
    return '\n'.join(L) + '\n'


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    lines = []
    for job in argv[1].split(','):
        err = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
        assert len(err) == 1, err
        lines += open(err[0], errors='replace').read().replace('\r', '\n').split('\n') + ['=== next job ===']
    out = read(lines)
    text = report(out)
    print(text, end='')
    if len(argv) > 2:
        d = Path(argv[2])
        d.mkdir(parents=True, exist_ok=True)
        (d / 'item97_read.txt').write_text(text)
        (d / 'item97_readings.json').write_text(json.dumps(out, indent=1, default=str))
    return 1 if out['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
