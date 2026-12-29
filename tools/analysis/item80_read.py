"""Item 80 (experiments_md 20261003_05 §5 item 80, design fixed 2026-11-30 before any number): BN-cone on P_f->P_s. BN whose
BatchNorm2d layers take their training statistics in PandarGT's cone (MODEL.BN_CONE), seeds 666 / 667, scored on Pandar64 val,
Car BEV AP_R40 IoU 0.7, rule A in the cone.

    python3 analysis/item80_read.py SUMMARY.txt PROTOCOLS_CAR.txt [PROTOCOLS_PED.txt] [OUT.json]

Per seed: N = BN-cone without adaptation, A = BN-cone + AdaBN-cone (item 45's mask), C = the BN control without adaptation
(item 79: 79.66 / 79.35). Words per seed on D: >= +2 "helps", |D| < 2 "level", <= -2 "hurts"; over the two seeds the common
word, else "mixed".
  H_cone   D = A - N   does AdaBN-cone work on a model trained with cone statistics?
  H_gain   D = A - C   does BN-cone + AdaBN-cone gain over the BN control without adaptation?
  H_train  D = N - C   does training with cone statistics alone change the control?
Not read unless the procedure check (29328 without adaptation) reproduces 79.66 within 0.05, every step exited 0, and every
BN-cone evaluation logged N_BNCONE ConeBatchNorm2d layers. plain (AdaBN on 360-degree clouds), conecrop (AdaBN-cone on clouds
cropped to the cone) and Pedestrian are reported beside, descriptive. Tests: tests/test_item80_read.py.
"""
import json
import re
import sys
from pathlib import Path

SEEDS = (666, 667)
ARMS = ('none', 'plain', 'cone', 'conecrop')
CONTROL = {666: 79.66, 667: 79.35}            # item 79: the BN control without adaptation, rule A
CONTROL_CONE = {666: 42.32, 667: 1.92}        # item 79: the BN control under AdaBN-cone (beside)
PC, PC_WANT, TOL = 'pc_none', 79.66, 0.05
N_BNCONE = '13'                               # CenterPoint's BatchNorm2d layers: 2D backbone 7, dense head 6 (item 79's gaps)


def parse_summary(lines):
    rows = {}
    for ln in lines:
        f = ln.split()
        if not f or f[0].startswith('#') or len(f) < 6:
            continue
        rows[f[0]] = dict(rc=int(f[3]), wandb=f[4], bncone=f[5])
    return rows


def parse_protocols(lines):
    out = {}
    for ln in lines:
        f = ln.split()
        if not f or not re.match(r'^(pc_none|(none|plain|cone|conecrop)_s\d+)$', f[0]):
            continue
        nums = [float(x) for x in re.findall(r'-?[0-9]+\.[0-9]+', ln)]
        if len(nums) >= 4:
            out[f[0]] = (nums[-2], nums[-1])
    return out


def word(d):
    return 'helps' if d >= 2 else ('hurts' if d <= -2 else 'level')


def both(ws):
    return ws[0] if len(set(ws)) == 1 else 'mixed'


def readings(summary, car):
    bad = []
    if PC not in summary or summary[PC]['rc'] != 0 or PC not in car:
        bad.append('procedure check not scored')
    elif abs(car[PC][0] - PC_WANT) > TOL:
        bad.append('procedure check %.2f against %.2f (tolerance %s)' % (car[PC][0], PC_WANT, TOL))
    for a in ARMS:
        for s in SEEDS:
            k = '%s_s%d' % (a, s)
            if k not in summary or summary[k]['rc'] != 0:
                bad.append('%s did not run cleanly' % k)
            elif summary[k]['bncone'] != N_BNCONE:
                bad.append('%s logged %s ConeBatchNorm2d layers, not %s' % (k, summary[k]['bncone'], N_BNCONE))
            elif k not in car:
                bad.append('%s has no rule-A Car value' % k)
    if bad:
        return dict(problems=bad)
    H = {}
    for name, f in (('H_cone', lambda s: car['cone_s%d' % s][0] - car['none_s%d' % s][0]),
                    ('H_gain', lambda s: car['cone_s%d' % s][0] - CONTROL[s]),
                    ('H_train', lambda s: car['none_s%d' % s][0] - CONTROL[s])):
        ds = [f(s) for s in SEEDS]
        H[name] = dict(word=both([word(d) for d in ds]), seeds=dict(zip(SEEDS, ds)))
    return dict(problems=[], H=H)


def report(car, ped, r):
    out = ['row             Car BEV / 3D (rule A)   Pedestrian BEV / 3D (rule A)']
    for k in [PC] + ['%s_s%d' % (a, s) for s in SEEDS for a in ARMS]:
        c = '%6.2f / %6.2f' % car[k] if k in car else '    NA'
        p = '%6.2f / %6.2f' % ped[k] if k in ped else '    NA'
        out.append('%-15s %-22s  %s' % (k, c, p))
    out.append('references (item 79, BN control): none %s; AdaBN-cone %s' % (CONTROL, CONTROL_CONE))
    if r['problems']:
        return '\n'.join(out + ['', 'NOT READ:'] + ['  ' + x for x in r['problems']])
    for k, h in r['H'].items():
        out.append('== %-8s %-6s %s' % (k, h['word'], '  '.join('s%d %+.2f' % (s, d) for s, d in h['seeds'].items())))
    return '\n'.join(out)


def main(argv):
    summary = parse_summary(Path(argv[1]).read_text().splitlines())
    car = parse_protocols(Path(argv[2]).read_text().splitlines())
    ped = parse_protocols(Path(argv[3]).read_text().splitlines()) if len(argv) > 3 and Path(argv[3]).exists() else {}
    r = readings(summary, car)
    print(report(car, ped, r))
    if len(argv) > 4:
        Path(argv[4]).write_text(json.dumps(dict(summary=summary, car=car, pedestrian=ped, **r), indent=1))
    return 0 if not r['problems'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
