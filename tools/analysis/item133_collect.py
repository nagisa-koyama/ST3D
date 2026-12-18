"""Collect item 133 M (experiments_md 20261003_05 §5 item 133, design fixed 2026-12-18 13:10 JST) and apply its fixed readings and
procedure checks. Reads only logs and the rule-A JSON (seconds; fine on the master node).

    python3 analysis/item133_collect.py --jobs 40941 40965 <P job> [--parts K W P] [--json out.json]

Per row (analysis/make_item133_configs.py M_ROWS): Car AP_R40 BEV / 3D at IoU 0.7 and BEV at IoU 0.5 from the row's adabn_eval log
(KITTI moderate; Waymo all objects); PandaSet-64 rows from analysis/item133_rule_a.py's JSON (rule A); the statistics line; the
W&B id from the evaluation jobs' logs.

Readings (verbatim from T05 item 133): mirror = L - P per seed on S'', `none`, and mirror_A with `target`; the paper's rule (mean
>= 2 with the same sign at both seeds; spread > 3 -> sign only). Not read "+" -> "no lattice cost at the training density on that
target". Where read "+": mirror_A <= 1/2 mirror or not read -> "mostly statistics"; mirror_A >= 2/3 mirror and read "+" -> "mostly
weights"; otherwise "partly". Group verdict over the three targets: consistent when all three agree, else mixed. Beside: P - O,
L - O, C1 - P on S'', IoU 0.5. Checks: (2) KITTI L `none` against 42a' within 0.05; (3) dL = L target - L none, |dL| <= 1 not
flagged; (4) every `target` row logs 1,000 statistics frames.
"""
import argparse
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import make_item133_configs as m133  # noqa: E402
from item42_collect import read_log, verdict  # noqa: E402

RULE_A = '/home/koyama/data/item133/M/rule_a.json'
K_42AP = {666: 66.89, 667: 66.12}   # 42a': L_K on its own thinned KITTI val, own statistics, Car moderate BEV (T05 item 42a')
NO_TERM = 'no lattice cost at the training density on that target'


def wandb_ids(jobs):
    out = {}
    pat = re.compile(r'View run (i133M[KWP]_\w+?_(?:none|target)_s\d+_\d+) at: https://wandb\.ai/nagisa/st3d/runs/([a-z0-9]+)')
    for j in jobs:
        for log in (TOOLS / 'logs').glob('output_%s_*.txt' % j):
            text = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text(errors='replace').replace('\r', '\n'))
            for m in pat.finditer(text):
                out[m.group(1)] = m.group(2)
    return out


def rule_a(path):
    if not Path(path).exists():
        return {}
    return {(r['stats'], r['row'], r['seed']): r for r in json.load(open(path)) if 'rule_A' in r}


def collect(jobs, parts):
    ids, ra = wandb_ids(jobs), rule_a(RULE_A)
    res = {}
    for part, row, seed, job, epoch, stats, cfg, _ in m133.M_ROWS:
        if part not in parts:
            continue
        t = m133.m_tag(part, row, seed, job, stats)
        got = read_log((m133.m_result_pkl(part, row, seed, job, epoch, stats, cfg).parent, 'log_adabn_*.txt', None))
        r = dict(part=part, row=row, seed=seed, job=job, stats=stats, wandb=ids.get(t), log=got)
        if part == 'P':
            a = ra.get((stats, row, seed))
            r['val'] = dict(bev07=a['rule_A'][0], d307=a['rule_A'][1], bev05=a['rule_A'][2],
                            as_scored=a['as_scored']) if a else None
        else:
            r['val'] = got
        res[t] = r
    return res


def value(res, part, row, seed, stats, key='bev07'):
    hit = [r for r in res.values() if (r['part'], r['row'], r['seed'], r['stats']) == (part, row, seed, stats)]
    return hit[0]['val'].get(key) if hit and hit[0]['val'] else None


def contrast(res, part, a, b, stats, key='bev07'):
    c = []
    for s in (666, 667):
        x, y = value(res, part, a, s, stats, key), value(res, part, b, s, stats, key)
        c.append(x - y if x is not None and y is not None else None)
    vd, mean, spread = verdict(c)
    return dict(seeds=c, mean=mean, spread=spread, verdict=vd)


def classify(no, ada):
    """The item 133 AdaBN reading of mirror (L - P on S'')."""
    if no['verdict'] == 'pending':
        return 'pending'
    if not no['verdict'].startswith('READ "+"'):
        return NO_TERM
    if ada['verdict'] == 'pending':
        return 'pending'
    if ada['verdict'] == 'n.d.' or ada['mean'] <= 0.5 * no['mean']:
        return 'mostly statistics'
    if ada['verdict'].startswith('READ "+"') and ada['mean'] >= 2.0 / 3.0 * no['mean']:
        return 'mostly weights'
    return 'partly'


def checks(res, parts):
    out = []
    if 'K' in parts:
        for s in (666, 667):
            v = value(res, 'K', 'L', s, 'none')
            out.append(('2 K L none s%d vs 42a\' %.2f' % (s, K_42AP[s]), v, None if v is None else abs(v - K_42AP[s]) <= 0.05))
    for part in parts:
        for s in (666, 667):
            a, n = value(res, part, 'L', s, 'target'), value(res, part, 'L', s, 'none')
            d = None if a is None or n is None else a - n
            out.append(('3 dL %s s%d (target - none)' % (part, s), d, None if d is None else abs(d) <= 1.0))
    for t, r in res.items():
        if r['log'] is None:
            continue
        st = r['log'].get('stats')
        ok = (st is not None and st['frames'] == '1000') if r['stats'] == 'target' else st is None
        if not ok:
            out.append(('4 stats line %s' % t, st, False))
    return out


def fmt(x, signed=False):
    return '-' if x is None else (('%+.2f' if signed else '%.2f') % x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--jobs', nargs='+', default=[])
    p.add_argument('--parts', nargs='+', default=['K', 'W', 'P'])
    p.add_argument('--json', default=None)
    args = p.parse_args()
    res = collect(args.jobs, args.parts)
    print('## rows (Car BEV / 3D @0.7, BEV @0.5; PandaSet-64 rule A)')
    for t, r in res.items():
        v = r['val'] or {}
        print('%-30s %7s %7s %7s  %s' % (t, fmt(v.get('bev07')), fmt(v.get('d307')), fmt(v.get('bev05')), r['wandb'] or '-'))
    summary = {}
    print('\n## contrasts')
    for key in ('bev07', 'bev05'):
        for part in args.parts:
            for name, a, b in (('mirror L - P', 'L', 'P'), ('P - O', 'P', 'O'), ('L - O', 'L', 'O'), ('C1 - P', 'C1', 'P')):
                c = {st: contrast(res, part, a, b, st, key) for st in ('none', 'target')}
                line = '%-5s %-2s %-13s ' % (key, part, name) + '  '.join(
                    '%s: %s / %s mean %s spread %s %s' % (st, fmt(c[st]['seeds'][0], True), fmt(c[st]['seeds'][1], True),
                                                         fmt(c[st]['mean'], True), fmt(c[st]['spread']), c[st]['verdict'])
                    for st in ('none', 'target'))
                if name.startswith('mirror') and key == 'bev07':
                    c['reading'] = classify(c['none'], c['target'])
                    if c['none']['mean'] and c['target']['mean'] is not None and c['none']['mean'] > 0:
                        c['removed_share'] = 1 - c['target']['mean'] / c['none']['mean']
                        line += '  removed by AdaBN %.0f %%' % (100 * c['removed_share'])
                    line += '  -> %s' % c['reading']
                print(line)
                summary['%s %s %s' % (key, part, name)] = c
    group = [summary.get('bev07 %s mirror L - P' % p, {}).get('reading', 'pending') for p in ('K', 'W', 'P')]
    gv = 'pending' if 'pending' in group else ('consistent: %s' % group[0] if len(set(group)) == 1 else 'mixed')
    print('\ngroup verdict (K, W, P): %s %s' % (gv, group))
    print('\n## procedure checks')
    ck = checks(res, args.parts)
    for name, v, ok in ck:
        print('%-45s %-10s %s' % (name, fmt(v, True) if isinstance(v, float) else v,
                                  {True: 'pass', False: 'FLAG', None: 'pending'}[ok]))
    if args.json:
        json.dump(dict(rows=res, contrasts=summary, group=gv, checks=ck), open(args.json, 'w'), indent=1, default=str)
        print('wrote', args.json)


if __name__ == '__main__':
    main()
