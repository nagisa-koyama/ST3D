"""Item 79 (experiments_md 20261003_05 §5 item 79, design fixed 2026-11-30 before any number): AdaBN in PandarGT's cone on
P_f->P_s (PandarGT-trained BN controls 29328 / 29603, Pandar64 val, Car BEV AP_R40 IoU 0.7, rule A in the cone).

    python3 analysis/item79_read.py SUMMARY.txt PROTOCOLS_CAR.txt [PROTOCOLS_PED.txt] [OUT.json]

Arms per seed: none, plain (AdaBN on 360-degree TRAIN clouds), mask (item 45's operator: every BatchNorm2d's statistics
over the cone's BEV cells), crop (TRAIN clouds cropped to the cone, then plain AdaBN). Words per arm and seed, D = arm -
none: >= +2 "helps", |D| < 2 "level", <= -2 "hurts"; share of the collapse removed = (arm - plain) / (none - plain).
Per arm: "removes the collapse" if D > -2 at both seeds; else "partly" if the share at seed 667 (plain's collapse there is
28.8) is >= 0.5; else "does not". Not read unless every step exited 0, none reproduces 79.66 / 79.35 and plain 74.73 /
50.55 within 0.05 (rule A), and the crop check passed. Pedestrian (IoU 0.5, rule A) is reported beside, descriptive.
Tests: tests/test_item79_read.py.
"""
import json
import re
import sys
from pathlib import Path

SEEDS = (666, 667)
ARMS = ('none', 'plain', 'mask', 'crop')
REF = {('none', 666): 79.66, ('none', 667): 79.35, ('plain', 666): 74.73, ('plain', 667): 50.55}
TOL = 0.05


def parse_summary(lines):
    rows = {}
    for ln in lines:
        f = ln.split()
        if not f or f[0].startswith('#'):
            continue
        rows[f[0]] = dict(rc=int(f[3]), wandb=f[4])
    return rows


def parse_protocols(lines):
    """label -> (rule-A BEV, rule-A 3D): the last two numbers pairs of a row line ('as_scored a / b   rule_A c / d')."""
    out = {}
    for ln in lines:
        f = ln.split()
        if not f or not re.match(r'^(none|plain|mask|crop)_s\d+$', f[0]):
            continue
        nums = [float(x) for x in re.findall(r'-?[0-9]+\.[0-9]+', ln)]
        if len(nums) >= 4:
            out[f[0]] = (nums[-2], nums[-1])
    return out


def word(d):
    return 'helps' if d >= 2 else ('hurts' if d <= -2 else 'level')


def readings(summary, car, crop_ok):
    bad = [] if crop_ok else ['the crop check did not pass']
    for a in ARMS:
        for s in SEEDS:
            k = '%s_s%d' % (a, s)
            if k not in summary or summary[k]['rc'] != 0:
                bad.append('%s did not run cleanly' % k)
            elif k not in car:
                bad.append('%s has no rule-A Car value' % k)
    for (a, s), v in REF.items():
        k = '%s_s%d' % (a, s)
        if k in car and abs(car[k][0] - v) > TOL:
            bad.append('%s reads %.2f against %.2f (tolerance %s)' % (k, car[k][0], v, TOL))
    if bad:
        return dict(problems=bad)
    H = {}
    for a in ('mask', 'crop'):
        per = []
        for s in SEEDS:
            x, n, p = car['%s_s%d' % (a, s)][0], car['none_s%d' % s][0], car['plain_s%d' % s][0]
            d = x - n
            per.append(dict(seed=s, value=x, D=d, word=word(d), share=(x - p) / (n - p) if n != p else None))
        if all(r['D'] > -2 for r in per):
            w = 'removes the collapse'
        elif per[1]['share'] is not None and per[1]['share'] >= 0.5:
            w = 'partly'
        else:
            w = 'does not'
        H[a] = dict(word=w, seeds=per)
    return dict(problems=[], H=H)


def report(car, ped, r):
    out = ['row          Car BEV / 3D (rule A)   Pedestrian BEV / 3D (rule A)']
    for a in ARMS:
        for s in SEEDS:
            k = '%s_s%d' % (a, s)
            c = '%6.2f / %6.2f' % car[k] if k in car else '    NA'
            p = '%6.2f / %6.2f' % ped[k] if k in ped else '    NA'
            out.append('%-12s %-22s  %s' % (k, c, p))
    if r['problems']:
        return '\n'.join(out + ['', 'NOT READ:'] + ['  ' + x for x in r['problems']])
    for a, h in r['H'].items():
        out.append('== %-5s %-22s %s' % (a, h['word'], '  '.join(
            's%d D %+.2f (%s, share %s)' % (x['seed'], x['D'], x['word'],
                                           'NA' if x['share'] is None else '%.2f' % x['share']) for x in h['seeds'])))
    return '\n'.join(out)


def main(argv):
    summary = parse_summary(Path(argv[1]).read_text().splitlines())
    car = parse_protocols(Path(argv[2]).read_text().splitlines())
    ped = parse_protocols(Path(argv[3]).read_text().splitlines()) if len(argv) > 3 and Path(argv[3]).exists() else {}
    chk = Path(argv[1]).parent / 'crop_check.txt'
    crop_ok = chk.exists() and chk.read_text().strip().splitlines()[-1] == 'PASS'
    r = readings(summary, car, crop_ok)
    print(report(car, ped, r))
    if len(argv) > 4:
        Path(argv[4]).write_text(json.dumps(dict(summary=summary, car=car, pedestrian=ped, **r), indent=1))
    return 0 if not r['problems'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
