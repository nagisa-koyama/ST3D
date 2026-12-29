"""Item 71b (experiments_md 20261003_05 §5 item 71b, design fixed 2026-11-30, before any number): item 71's `st` rows on the
pre-declared second pair nuScenes -> Waymo, pooled Car BEV AP_R40 IoU 0.7 on Waymo val (every 5th frame, KITTI metric).
UDA-LEGAL in operation; Waymo val labels score only.

    python3 analysis/item71b_n2w_read.py SUMMARY.txt [READINGS.json]

SUMMARY.txt ("label bev 3d exit wandb rangebn" per line) is written by scripts/_item71b_n2w_20261130.sh. Labels:
smoke_ada_s_s666, pc_ctrl25743, xc_st_testpy_s666, st_<arm>_s<seed> for arm none / ada / none_s / ada_s.
References (fixed): item 74a's 41a BN rows on the same config (job 37540) per seed, and the Waymo oracle 27179 (65.92).
Readings, item 71's words on pooled only (no Waymo ring tool): g = O - X; against Y, delta = X - Y, R = delta / g(Y).
  H_A ada vs BN_ada; H_S ada_s vs BN_ada; H_0 none and none_s vs BN_none; D_r = ada_s - ada (item 71's dword).
  H_none_s,ada: none_s against BN + AdaBN's three-seed mean with item 68's words (beats / level / below / no verdict).
Nothing is read unless the smoke ran, the procedure check reproduces 2.2001 within 0.05, the test.py cross-check equals
st_none_s666 within 0.05, every row is scored and every row logged 34 RangeBN layers.
Tests: tests/test_item71b_n2w.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item71_rsbn_real import dword, word  # noqa: E402
from item68_norm_swap import word as word68  # noqa: E402

SEEDS = (666, 667, 668)
ARMS = ('none', 'ada', 'none_s', 'ada_s')
O = 65.92                                                   # Waymo oracle 27179 (W&B 1v6bbjhc), same protocol
BN_NONE = {666: 1.1372, 667: 1.6921, 668: 1.6815}           # item 74a, job 37540: 41a without adaptation
BN_ADA = {666: 43.9216, 667: 39.2409, 668: 42.5475}         # item 74a, job 37540: 41a + full AdaBN (1,000 train clouds)
PC_LABEL, PC_LOGGED, TOL = 'pc_ctrl25743', 2.2001, 0.05
XC_LABEL = 'xc_st_testpy_s666'
SMOKE = 'smoke_ada_s_s666'
N_RANGEBN = '34'
S = 0.239


def _num(x):
    return None if x == 'NA' else float(x)


def parse(lines):
    rows = {}
    for line in lines:
        f = line.split()
        if not f or f[0].startswith('#'):
            continue
        if len(f) < 6:
            raise ValueError('malformed summary line: %r' % line)
        label, bev, d3, rc, wandb, nb = f[:6]
        rows[label] = dict(bev=_num(bev), d3=_num(d3), rc=int(rc), wandb=wandb, rangebn=nb)
    return rows


def label(arm, seed):
    return 'st_%s_s%d' % (arm, seed)


def problems(rows):
    out = []
    sm = rows.get(SMOKE)
    if sm is None or sm['bev'] is None or sm['rc'] != 0:
        out.append('smoke did not run cleanly')
    pc = rows.get(PC_LABEL)
    if pc is None or pc['bev'] is None:
        out.append('procedure check not scored')
    elif abs(pc['bev'] - PC_LOGGED) > TOL:
        out.append('procedure check %.4f against the logged %s (tolerance %s)' % (pc['bev'], PC_LOGGED, TOL))
    for arm in ARMS:
        for s in SEEDS:
            r = rows.get(label(arm, s))
            if r is None or r['bev'] is None or r['rc'] != 0:
                out.append('%s not scored' % label(arm, s))
            elif r['rangebn'] != N_RANGEBN:
                out.append('%s logged %s RangeBN layers, not %s' % (label(arm, s), r['rangebn'], N_RANGEBN))
    xc, nn = rows.get(XC_LABEL), rows.get(label('none', 666))
    if xc is None or xc['bev'] is None:
        out.append('test.py cross-check not scored')
    elif nn is not None and nn['bev'] is not None and abs(xc['bev'] - nn['bev']) > TOL:
        out.append('test.py cross-check %.4f against st_none_s666 %.4f (tolerance %s)' % (xc['bev'], nn['bev'], TOL))
    return out


def per_seed(rows, arm, ref):
    out = []
    for s in SEEDS:
        x = rows[label(arm, s)]['bev']
        g = O - ref[s]
        d = x - ref[s]
        out.append(dict(seed=s, delta=d, R=d / g if g > 0 else None))
    return out


def readings(rows):
    bad = problems(rows)
    if bad:
        return dict(problems=bad)
    H = {}
    for name, arm, ref in (('H_A', 'ada', BN_ADA), ('H_S', 'ada_s', BN_ADA), ('H_0_none', 'none', BN_NONE),
                           ('H_0_none_s', 'none_s', BN_NONE)):
        ps = per_seed(rows, arm, ref)
        H[name] = dict(word=word(ps), seeds=ps)
    dr = [rows[label('ada_s', s)]['bev'] - rows[label('ada', s)]['bev'] for s in SEEDS]
    H['D_r'] = dict(word=dword(dr, 'the row-step lookup adds', 'it costs', 'adds nothing'), seeds=dr)
    vals = [rows[label('none_s', s)]['bev'] for s in SEEDS]
    ada_mean = sum(BN_ADA.values()) / len(SEEDS)
    d, w = word68(vals, ada_mean, 'none_s')
    H['H_none_s_ada'] = dict(word=w, d=d, mean=sum(vals) / len(vals), ref=ada_mean)
    a, s_ = H['H_A']['word'], H['H_S']['word']
    st_passes = (a in ('most', 'partly') or s_ in ('most', 'partly')) and 'widens' not in (a, s_)
    lookup_passes = H['H_0_none_s']['word'] == 'most' and w in ('none_s beats BN', 'level')
    return dict(problems=[], H=H, st_passes=st_passes, lookup_passes=lookup_passes)


def report(rows, r):
    out = ['label                 BEV      3D  exit  W&B       RangeBN']
    for k, v in rows.items():
        b = 'NA' if v['bev'] is None else '%.2f' % v['bev']
        z = 'NA' if v['d3'] is None else '%.2f' % v['d3']
        out.append('%-20s %6s %6s %5d  %-9s %s' % (k, b, z, v['rc'], v['wandb'], v['rangebn']))
    if r['problems']:
        out += ['', 'NOT READ:'] + ['  ' + p for p in r['problems']]
        return '\n'.join(out)
    out += ['', 'references: BN_none %s, BN_ada %s (item 74a, 37540); oracle %.2f (27179); s = %s' % (
        BN_NONE, BN_ADA, O, S)]
    for k, h in r['H'].items():
        if k == 'D_r':
            out.append('== %-12s %-26s %s' % (k, h['word'], ' / '.join('%+.2f' % x for x in h['seeds'])))
        elif k == 'H_none_s_ada':
            out.append('== %-12s %-26s d %+.2f (mean %.2f against %.2f)' % (k, h['word'], h['d'], h['mean'], h['ref']))
        else:
            out.append('== %-12s %-26s %s' % (k, h['word'], ' '.join('%+.2f (R %.2f)' % (x['delta'], x['R']) for x in h['seeds'])))
    out.append('== per-range training (st) passes the second pair: %s' % r['st_passes'])
    out.append('== row-step lookup without target data passes the second pair: %s' % r['lookup_passes'])
    return '\n'.join(out)


def main():
    rows = parse(Path(sys.argv[1]).read_text().splitlines())
    r = readings(rows)
    print(report(rows, r))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(dict(rows=rows, readings=r), indent=1))
    return 0 if not r['problems'] else 1


if __name__ == '__main__':
    sys.exit(main())
