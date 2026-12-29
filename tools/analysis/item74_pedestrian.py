"""Item 74p (experiments_md 20261003_05 §5, under item 74c; design fixed 2026-11-30 before the values were read, one value
disclosed there): Pedestrian read-out of the normalization rows (items 68, 74a, 74b, 74c). Descriptive, beside Car's.

    python3 analysis/item74_pedestrian.py [OUT.json]

Metric: Pedestrian AP_R40 at IoU 0.5, BEV and 3D, the moderate column (KITTI) or the KITTI-metric column (Waymo, nuScenes,
where the three columns are equal). Gate: Car BEV AP_R40 at IoU 0.7 in the same evaluation block reproduces the value the
Car reading used, within 0.01; a log with several blocks is read at the block that passes. Words: item 68's on Pedestrian
BEV (d = arm mean - BN reference mean), with "beats" / "below" also needing |d| >= the floor (max - min of BN + AdaBN's
Pedestrian seeds on the pair) where BN + AdaBN has two or more seeds. Tests: tests/test_item74_pedestrian.py.
"""
import json
import os
import re
import sys
from pathlib import Path

GATE = 0.01
LOGS = '/home/koyama/code/ST3D/tools/logs'
D68 = '/home/koyama/data/item68/item68_kitti_manifest.json'
D74 = '/home/koyama/data'
HEAD_CAR = 'Car AP_R40@0.70, 0.70, 0.70:'
HEAD_PED = 'Pedestrian AP_R40@0.50, 0.50, 0.50:'
_ROW = re.compile(r'^(bev|3d)\s+AP:\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)')


def blocks(text):
    """Every evaluation block of a log, in order: dict(car_bev, ped_bev, ped_3d), moderate (second) column.
    A block is one Car AP_R40@0.70 header plus the next Pedestrian AP_R40@0.50 header before the next Car header."""
    lines = text.replace('\r', '\n').split('\n')
    out, cur, want = [], None, None

    def grab(i):
        got = {}
        for ln in lines[i + 1:i + 5]:
            m = _ROW.match(ln.strip())
            if m:
                got[m.group(1)] = float(m.group(3))
        return got

    for i, ln in enumerate(lines):
        s = ln.strip()
        if s == HEAD_CAR:
            if cur is not None:
                out.append(cur)
            g = grab(i)
            cur = dict(car_bev=g.get('bev'), ped_bev=None, ped_3d=None)
        elif s == HEAD_PED and cur is not None and cur['ped_bev'] is None:
            g = grab(i)
            cur['ped_bev'], cur['ped_3d'] = g.get('bev'), g.get('3d')
    if cur is not None:
        out.append(cur)
    return out


def pick(bl, car):
    """The block whose Car BEV reproduces `car` within GATE, else None; several passing blocks must agree on Pedestrian."""
    ok = [b for b in bl if b['car_bev'] is not None and abs(b['car_bev'] - car) <= GATE and b['ped_bev'] is not None]
    if not ok:
        return None
    if any(abs(b['ped_bev'] - ok[0]['ped_bev']) > 1e-6 for b in ok):
        raise ValueError('passing blocks disagree on Pedestrian: %r' % ok)
    return ok[0]


def word(vals, ref_vals, floor):
    """Item 68's words on Pedestrian BEV against the reference's mean; floor None = no floor condition."""
    ref = sum(ref_vals) / len(ref_vals)
    d = sum(vals) / len(vals) - ref
    big = floor is None or abs(d) >= floor
    if d >= 5 and all(v > ref for v in vals) and big:
        w = 'beats'
    elif abs(d) < 3:
        w = 'level'
    elif d <= -5 and all(v < ref for v in vals) and big:
        w = 'below'
    else:
        w = 'no verdict'
    return d, w


def summary_value(path, label):
    for ln in Path(path).read_text().splitlines():
        f = ln.split()
        if f and f[0] == label:
            return float(f[1])
    raise KeyError('%s not in %s' % (label, path))


def manifest():
    """(pair, arm, seed, log path, Car BEV the reading used)."""
    rows = []
    for r in json.load(open(D68)):
        arm = r['row']
        if arm == 'BN_ada':
            log = '%s/error_%d_i41ev%s.txt' % (LOGS, r['job'], str(r['seed'])[-1])
        else:
            d = os.path.dirname(r['result'])
            ev = sorted(f for f in os.listdir(d) if f.startswith('log_eval'))
            log = os.path.join(d, ev[-1]) if ev else None
        rows.append(('N→K', arm, r['seed'], log, r['logged_bev']))
    k = D74 + '/item74c/n2k'
    rows.append(('N→K', 'frame-LN', 666, k + '/fLN_s666.log', summary_value(k + '/summary.txt', 'fLN_s666')))
    w = D74 + '/item74/n2w'
    for arm in ('BN_none', 'BN_ada', 'LN', 'GN'):
        for s in (666, 667, 668):
            lab = '%s_s%d' % (arm, s)
            rows.append(('N→W', arm, s, '%s/%s.log' % (w, lab), summary_value(w + '/summary.txt', lab)))
    b, c = D74 + '/item74/l2n', D74 + '/item74c/l2n'
    for arm, lab in (('BN_none', 'pc_none'), ('BN_ada', 'pc_ada'), ('LN', 'LN_s666'), ('GN', 'GN_s666')):
        rows.append(('L→N', arm, 666, '%s/%s.log' % (b, lab), summary_value(b + '/summary.txt', lab)))
    rows.append(('L→N', 'frame-LN', 666, c + '/fLN_s666.log', summary_value(c + '/summary.txt', 'fLN_s666')))
    return rows


def read(rows, reader):
    """reader(path) -> the log's text ('' for a missing log: the row is not read)."""
    out = []
    for pair, arm, seed, log, car in rows:
        r = dict(pair=pair, arm=arm, seed=seed, log=log, car_used=car, read=False)
        if log:
            b = pick(blocks(reader(log)), car)
            if b is not None:
                r.update(read=True, car_bev=b['car_bev'], ped_bev=b['ped_bev'], ped_3d=b['ped_3d'])
        out.append(r)
    return out


def readings(out):
    res = []
    for pair in dict.fromkeys(r['pair'] for r in out):
        got = [r for r in out if r['pair'] == pair and r['read']]
        by = {}
        for r in got:
            by.setdefault(r['arm'], []).append(r)
        ada = [r['ped_bev'] for r in by.get('BN_ada', [])]
        floor = (max(ada) - min(ada)) if len(ada) >= 2 else None
        for arm, rs in by.items():
            if arm.startswith('BN'):
                continue
            vals = [r['ped_bev'] for r in rs]
            row = dict(pair=pair, arm=arm, seeds=[r['seed'] for r in rs], ped_bev=vals, ped_3d=[r['ped_3d'] for r in rs],
                       floor=floor)
            for ref in ('BN_none', 'BN_ada'):
                rv = [r['ped_bev'] for r in by.get(ref, [])]
                row[ref] = word(vals, rv, floor) if rv else None
            res.append(row)
    return res


def report(out, res):
    lines = ['pair  arm        seed  Car used  Car here  Ped BEV  Ped 3D  read']
    for r in out:
        lines.append('%-5s %-10s %4d  %8.4f  %8s  %7s  %6s  %s' % (
            r['pair'], r['arm'], r['seed'], r['car_used'], '%.4f' % r['car_bev'] if r['read'] else '-',
            '%.2f' % r['ped_bev'] if r['read'] else '-', '%.2f' % r['ped_3d'] if r['read'] else '-', r['read']))
    lines.append('')
    for x in res:
        fl = 'no floor (one BN seed)' if x['floor'] is None else 'floor %.2f' % x['floor']
        lines.append('== %s %-9s mean BEV %.2f / 3D %.2f (%d seed%s; %s)' % (
            x['pair'], x['arm'], sum(x['ped_bev']) / len(x['ped_bev']), sum(x['ped_3d']) / len(x['ped_3d']),
            len(x['seeds']), '' if len(x['seeds']) == 1 else 's', fl))
        for ref in ('BN_none', 'BN_ada'):
            if x[ref]:
                lines.append('     vs %-8s d %+6.2f  %s' % (ref, x[ref][0], x[ref][1]))
    return '\n'.join(lines)


def main():
    rows = manifest()
    out = read(rows, reader=lambda p: Path(p).read_text() if p and os.path.exists(p) else '')
    res = readings(out)
    print(report(out, res))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(dict(rows=out, readings=res), indent=1, ensure_ascii=False))
    return 0 if all(r['read'] for r in out) else 1


if __name__ == '__main__':
    sys.exit(main())
