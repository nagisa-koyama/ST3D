"""Item 75's manifest and readings (experiments_md 20261003_05 §5 item 75; user 2026-11-29 「(a)と(b)を実施して」; design fixed
before any number). Analysis: KITTI val labels score only.

    python3 analysis/item75_read.py manifest MANIFEST.json <label>_s<seed>=<log> ...
    python3 analysis/item38_kitti_rings.py ap MANIFEST.json AP.json --real-kernel --workers 4
    python3 analysis/item75_read.py read SHARES.json AP.json [READINGS.json] [--pair n2k|n2w]

Item 75b (the pre-declared second pair, nuScenes -> Waymo, user 2026-11-29 「1, 2実施」): the same readings with `--pair n2w`.
There the rings are item 50's Waymo rings (analysis/item75_waymo_rings.py), the identity is against item 74a's BN + AdaBN
(43.9216 / 39.2409 / 42.5475), and O_far comes from the Waymo oracle rows `O_s666` (26398 scored by 27179) and `O_s667`
(31624, 2 x 3 per-GPU BN) in the same AP file, which must reproduce their logged values too. `O_s667` is only a label:
31624 ran at seed 666 (O2's seed 667 is 31811), so O_far is the mean of two seed-666 runs at two layouts.

(a) The premise, at the BEV input map (188 x 188): "the shares differ" if |e(src_aug) - e(tgt_train)| >= 0.05, else "the
    shares do not differ" (e = the mean empty share; src_aug = nuScenes train as the source's BatchNorm saw it, tgt_train =
    KITTI train as AdaBN reads it). Per ring and per map size: descriptive.
(b) Rows `own_s<seed>` (share-mixed AdaBN at the batch's own share = plain AdaBN) and `share_s<seed>` (at src_aug's share)
    on 41a's BN checkpoints, seeds 666-668. far = the mean of the 20-30 and 30-40 m rings (item 68's FAR), Car BEV moderate.
    Delta(s) = far(share_s) - far(own_s); G(s) = O_far - far(own_s), O_far = the S2 oracle's two-seed far mean (O_ada, item
    68-pre); R = mean Delta / mean G.
    - "supports": R >= 0.5 and Delta > 0 at every seed (the share swap closes at least half of AdaBN's far residual);
    - "against": |mean Delta| < 2;
    - "widens": mean Delta <= -2 and Delta < 0 at every seed;
    - otherwise "partly".
    Procedure checks first, or nothing is read: every row reproduces its logged pooled value (item 38's 0.02), and each
    `own_s` row reproduces 41a's logged BN + AdaBN (63.0041 / 66.7336 / 67.7292) within 0.05.
Descriptive: near (0-20 m), 40-70.4 m, pooled BEV and 3D, per ring.
Tests: tests/test_item75_read.py.
"""
import json
import re
import sys
from pathlib import Path

SEEDS = (666, 667, 668)
ADA_LOGGED = {666: 63.0041, 667: 66.7336, 668: 67.7292}       # 41a's BN + AdaBN (i41_adabn_1gpu_s*), item 68's design values
ADA_LOGGED_N2W = {666: 43.9216, 667: 39.2409, 668: 42.5475}   # 41a's checkpoints under AdaBN on Waymo val, item 74a (37540)
ADA_TOL = 0.05
O_RINGS = {666: [94.833, 94.5897, 83.6975, 70.2921, 39.8042],  # O_ada (26843 / 31817), item 68-pre, CUDA kernel
           667: [90.6285, 93.7091, 84.2891, 66.8559, 36.7551]}
FAR, NEAR, BEYOND = (2, 3), (0, 1), (4,)
PREMISE = 0.05
INPUT = '188x188'


def _m(v, idx):
    return sum(v[i] for i in idx) / len(idx)


O_FAR = sum(_m(O_RINGS[s], FAR) for s in O_RINGS) / len(O_RINGS)


def resolve_log(label, path):
    """One manifest row from an evaluation log: its result.pkl, W&B run and logged moderate Car BEV / 3D (item 38's rule)."""
    m = re.match(r'(.+)_s(\d+)$', label)
    out = dict(group='item75', row=m.group(1), seed=int(m.group(2)), job=None, log=str(path))
    try:
        lines = Path(path).read_bytes().decode('utf-8', 'replace').replace('\r', '\n').split('\n')
    except OSError:
        return dict(out, status='no log')
    saves = [i for i, ln in enumerate(lines) if 'Result is save to' in ln]
    if not saves:
        return dict(out, status='no evaluation in the log')
    i = saves[-1]
    res_dir = lines[i].split('Result is save to ', 1)[1].strip().replace('/storage/', '/home/koyama/data/')
    head = lines[:i]
    runs = [ln for ln in head if 'Run data is saved locally in' in ln]
    blocks = [k for k, ln in enumerate(head) if ln.startswith('Car AP_R40@0.70, 0.70, 0.70')]
    bev = float(head[blocks[-1] + 2].split(':')[1].split(',')[1]) if blocks else None
    d3 = float(head[blocks[-1] + 3].split(':')[1].split(',')[1]) if blocks else None
    return dict(out, status='ok', result=str(Path(res_dir) / 'result.pkl'),
                wandb=runs[-1].rsplit('-', 1)[1].strip() if runs else None, logged_bev=bev, logged_3d=d3)


def premise(shares):
    s, t = shares['sets']['src_aug'], shares['sets']['tgt_train']
    d = t['resolutions'][INPUT]['mean'] - s['resolutions'][INPUT]['mean']
    return d, ('the shares differ' if abs(d) >= PREMISE else 'the shares do not differ')


def word(deltas, gaps):
    md, mg = sum(deltas) / len(deltas), sum(gaps) / len(gaps)
    r = md / mg if mg else float('nan')
    if r >= 0.5 and all(x > 0 for x in deltas):
        return r, 'supports'
    if abs(md) < 2.0:
        return r, 'against'
    if md <= -2.0 and all(x < 0 for x in deltas):
        return r, 'widens'
    return r, 'partly'


def problems(ap_rows, pair='n2k'):
    by = {(r['row'], r['seed']): r for r in ap_rows}
    out = []
    ada = ADA_LOGGED if pair == 'n2k' else ADA_LOGGED_N2W
    if pair == 'n2w':
        for s in (666, 667):
            r = by.get(('O', s))
            if r is None:
                out.append(f'O_s{s} not scored')
            elif not r.get('reproduced'):
                out.append(f'O_s{s} pooled {r["pooled"]["bev"]:.4f} does not reproduce its logged {r["logged_bev"]}')
    for name in ('own', 'share'):
        for s in SEEDS:
            r = by.get((name, s))
            if r is None:
                out.append(f'{name}_s{s} not scored')
            elif not r.get('reproduced'):
                out.append(f'{name}_s{s} pooled {r["pooled"]["bev"]:.4f} does not reproduce its logged {r["logged_bev"]}')
    for s in SEEDS:
        r = by.get(('own', s))
        if r is not None and r.get('logged_bev') is not None and abs(r['logged_bev'] - ada[s]) > ADA_TOL:
            out.append(f'own_s{s} {r["logged_bev"]} is not 41a\'s BN + AdaBN {ada[s]} (identity, tolerance {ADA_TOL})')
    return out


def readings(shares, ap, pair='n2k'):
    d, pw = premise(shares)
    rows = ap['rows']
    bad = problems(rows, pair)
    out = dict(pair=pair, premise=dict(diff_tgt_minus_src=d, word=pw), problems=bad)
    if bad:
        return dict(out, H='not read')
    by = {(r['row'], r['seed']): r for r in rows}
    ring = lambda name, s: [x['bev'] for x in by[(name, s)]['rings']]  # noqa: E731
    o_far = O_FAR if pair == 'n2k' else sum(_m(ring('O', s), FAR) for s in (666, 667)) / 2
    deltas = [_m(ring('share', s), FAR) - _m(ring('own', s), FAR) for s in SEEDS]
    gaps = [o_far - _m(ring('own', s), FAR) for s in SEEDS]
    r, w = word(deltas, gaps)
    desc = {}
    for key, idx in (('near', NEAR), ('beyond_40', BEYOND)):
        desc[key] = [_m(ring('share', s), idx) - _m(ring('own', s), idx) for s in SEEDS]
    desc['pooled_bev'] = [by[('share', s)]['pooled']['bev'] - by[('own', s)]['pooled']['bev'] for s in SEEDS]
    desc['pooled_3d'] = [by[('share', s)]['pooled']['3d'] - by[('own', s)]['pooled']['3d'] for s in SEEDS]
    return dict(out, H=w, R=r, delta_far=deltas, gap_far=gaps, O_far=o_far, descriptive=desc)


def report(shares, ap, r):
    out = ['item 75%s: the empty-BEV-cell share hypothesis (nuScenes -> %s)' % (('', 'KITTI') if r.get('pair', 'n2k') == 'n2k'
                                                                              else ('b', 'Waymo')),
           '', '(a) mean empty share (std over frames)']
    sets = shares['sets']
    keys = list(next(iter(sets.values()))['resolutions']) + ['ring ' + k for k in next(iter(sets.values()))['rings']]
    out.append('%-14s' % 'set' + ''.join('%17s' % k for k in keys))
    for name, s in sets.items():
        vals = list(s['resolutions'].values()) + list(s['rings'].values())
        out.append('%-14s' % name + ''.join('%10.4f (%.3f)' % (v['mean'], v['std']) for v in vals))
    p = r['premise']
    out.append(f'premise at {INPUT}: e(tgt_train) - e(src_aug) = {p["diff_tgt_minus_src"]:+.4f}: {p["word"]}')
    out.append('\n(b) Car BEV moderate by ring (0-10 / 10-20 / 20-30 / 30-40 / beyond 40 m), pooled BEV / 3D')
    for row in ap['rows']:
        out.append('%-6s s%d %s | %.2f / %.2f | logged %s reproduced %s' % (
            row['row'], row['seed'], ' / '.join('%6.2f' % x['bev'] for x in row['rings']), row['pooled']['bev'],
            row['pooled']['3d'], row['logged_bev'], row['reproduced']))
    if r['problems']:
        out.append('\nNOT READ:')
        out += ['  - ' + x for x in r['problems']]
        return '\n'.join(out)
    out.append(f'\nO_far {r["O_far"]:.2f}; far gap of plain AdaBN (own) per seed: ' + ' / '.join('%.2f' % g for g in r['gap_far']))
    out.append('Delta far (share - own) per seed: ' + ' / '.join('%+.2f' % x for x in r['delta_far'])
               + f'; R = {r["R"]:+.3f}: **{r["H"]}**')
    for k, v in r['descriptive'].items():
        out.append(f'  {k}: ' + ' / '.join('%+.2f' % x for x in v))
    return '\n'.join(out)


def main(argv):
    if len(argv) >= 3 and argv[1] == 'manifest':
        rows = [resolve_log(*a.split('=', 1)) for a in argv[3:]]
        Path(argv[2]).write_text(json.dumps(rows, indent=1))
        for x in rows:
            print(x['row'], x['seed'], x['status'], x.get('logged_bev'), x.get('wandb'))
        return 0 if rows and all(x['status'] == 'ok' for x in rows) else 1
    pair = 'n2k'
    if '--pair' in argv:
        i = argv.index('--pair'); pair = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
        if pair not in ('n2k', 'n2w'):
            print(__doc__)
            return 2
    if len(argv) in (4, 5) and argv[1] == 'read':
        shares, ap = json.load(open(argv[2])), json.load(open(argv[3]))
        r = readings(shares, ap, pair)
        print(report(shares, ap, r))
        if len(argv) == 5:
            Path(argv[4]).write_text(json.dumps(r, indent=1))
        return 1 if r['problems'] else 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
