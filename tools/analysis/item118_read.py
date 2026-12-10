"""Item 118, IA-SSD's lattice term at a second training seed on five targets (experiments_md 20261003_05 §5 item 118; ANALYSIS:
target labels train and score). Host python is enough (stdlib only).

    python3 analysis/item118_read.py [OUT_DIR]                 reads every row of OUT_DIR/jobs.tsv that has finished
    python3 analysis/item118_read.py --adabn-misses [OUT_DIR]  prints the Waymo rows whose `none` scoring misses its check

Rows: item 98's x4 IA-SSD P (lattice) and L (equal density, random) on Waymo, KITTI, Lyft-40, PandaSet-64 (P64) and
PandaSet-GT (PGT), retrained with --seed 667. OUT_DIR/jobs.tsv holds "<target> <row> <job>" lines (default OUT_DIR
/home/koyama/data/item118). Seed 666 is read from item 98's records (/home/koyama/data/item98/*.json), not re-scored.

A row's value is formed as item 98 formed it, by item 98's own readers: the mean of two scorings on Waymo, KITTI and Lyft-40,
one rule-A scoring on P64 and PGT. Car AP_R40 at IoU 0.7, BEV (3D beside).

Procedure checks of a seed-667 row, else the row is not read:
- item 98's own checks (config, checkpoint of the job's own run, epoch, tags, evaluation view);
- its training log against the seed-666 twin's: the argument dump differs in seed, run_name and extra_tag only, the seed is
  667 with fix_random_seed, and the resolved configuration (every cfg line) is identical;
- each "point calibration: measured" line (Waymo, Lyft-40 and P64 L rows) within 2 % of the twin's points per frame.

Reading, III-C of the manuscript, per target, d_k = L_k - P_k at k = 666, 667:
  mean >= +2 and both d > 0 -> "above"; mean <= -2 and both d < 0 -> "below"; |mean| < 2 -> "within 2 AP"; otherwise "not
  interpreted". "provisional" is added where 2 <= |mean| < 4, and "sign only" where the two d differ by more than 3 AP.
AdaBN (Waymo only, the one target where item 109 reads the lattice term at seed 666): `none` must lie within the span of the
row's two recorded scorings widened by 0.05; a miss is redrawn once (suffix _d2); a second miss leaves the row unread.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item98_kitti_row_read as K  # noqa: E402
import item98_lyft_row_read as LY  # noqa: E402
import item98_pandaset_row_read as PS  # noqa: E402
import item98_row_read as W  # noqa: E402

OUT = '/home/koyama/data/item118'
R98 = Path('/home/koyama/data/item98')
R109 = Path('/home/koyama/data/item109/waymo/summary.txt')
SEED = 667
NAMES = {'W': 'Waymo', 'K': 'KITTI', 'L40': 'Lyft-40', 'P64': 'PandaSet-64', 'PGT': 'PandaSet-GT'}
TWIN = {('W', 'P'): 38482, ('W', 'L'): 38486, ('K', 'P'): 38538, ('K', 'L'): 38541, ('L40', 'P'): 38545,
        ('L40', 'L'): 38546, ('P64', 'P'): 38612, ('P64', 'L'): 38611, ('PGT', 'P'): 38581, ('PGT', 'L'): 38582}
# CenterPoint's lattice terms at seeds 666 / 667 (manuscript tab:latden and its text; KITTI's third seed is 9.5), beside only.
CP = {'W': (35.80, 44.03), 'K': (48.3, 29.1), 'L40': (20.68, 28.12), 'P64': (35.86, 35.07), 'PGT': (18.75, 26.94)}
A = 'cfgs/da-ieee-access-analysis/item98/'
EVAL_W, EPOCH_W = A + 'iassd-x4-pb-evalonly-on-waymo.yaml', 7
MAY_DIFFER = {'seed', 'run_name', 'extra_tag'}


def word(d):
    """III-C's word for the per-seed differences d (two seeds)."""
    m = sum(d) / len(d)
    if abs(m) < 2:
        w = 'within 2 AP'
    elif m >= 2 and min(d) > 0:
        w = 'above'
    elif m <= -2 and max(d) < 0:
        w = 'below'
    else:
        w = 'not interpreted'
    if w in ('above', 'below') and abs(m) < 4:
        w += ', provisional'
    if max(d) - min(d) > 3:
        w += ', seeds differ by over 3 AP: sign only'
    return w


def setup(lines):
    """The training part's argument dump {key: value}, its resolved cfg lines and the calibration's points per frame."""
    args, cfg, cal, batch = {}, [], [], None
    for line in lines:
        if re.search(r'test\.py \d+ +INFO\] +cfg_file ', line):
            break
        m = re.search(r'train\.py \d+ +INFO\] +([A-Za-z_]+) +(.*\S)\s*$', line)
        if m and m.group(1) not in args and not cfg:
            args[m.group(1)] = m.group(2)
        m = re.search(r'global batch size: (.*\S)', line)
        if m and batch is None:
            batch = m.group(1)
        m = re.search(r'config\.py \d+ +INFO\] +(cfg\..*\S)\s*$', line) or re.match(r'(cfg\.\S+ = edict\(\))\s*$', line)
        if m:
            cfg.append(m.group(1))
        m = re.search(r'point calibration: measured (\S+) over (\d+) frames, (\d+) pts/frame', line)
        if m:
            cal.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return dict(args=args, cfg=cfg, cal=cal, batch=batch)


def twin_problems(new, old, seed=SEED):
    """What makes the seed-667 row differ from its seed-666 twin in more than the seed."""
    out = []
    a, b = new['args'], old['args']
    if a.get('seed') != str(seed) or a.get('fix_random_seed') != 'True':
        out.append('seed %s, fix_random_seed %s (want %d, True)' % (a.get('seed'), a.get('fix_random_seed'), seed))
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in MAY_DIFFER)
    if diff:
        out.append('arguments differ from the twin: ' + ', '.join('%s %s / %s' % (k, a.get(k), b.get(k)) for k in diff))
    if new['batch'] is None or new['batch'] != old['batch']:
        out.append('global batch size %s, twin %s' % (new['batch'], old['batch']))
    if not new['cfg'] or new['cfg'] != old['cfg']:
        d = sorted(set(new['cfg']) ^ set(old['cfg']))
        out.append('resolved configuration differs from the twin (%d / %d lines): %s' % (
            len(new['cfg']), len(old['cfg']), '; '.join(d[:3])[:300]))
    if [c[:2] for c in new['cal']] != [c[:2] for c in old['cal']]:
        out.append('calibration lines %s, twin %s' % (new['cal'], old['cal']))
    elif any(abs(x[2] - y[2]) > 0.02 * y[2] for x, y in zip(new['cal'], old['cal'])):
        out.append('calibration points per frame %s, twin %s (over 2 %%)' % (new['cal'], old['cal']))
    return out


def waymo_value(lines, job, row, seed=SEED):
    """Item 98's Waymo value, after the check of config and checkpoint that its reader does not make."""
    p = LY.parse(lines)
    prob = []
    for r in (1, 2):
        tag = 'i98_W_%s_x4_s%s_%s_r%d' % (row, seed, job, r)
        s = p['tags'].get(tag)
        want = '-%s/files/ckpt/checkpoint_epoch_%d.pth' % (p['first_run'], EPOCH_W)
        if s is None or s['cfg_file'] != EVAL_W or not (s['ckpt'] or '').endswith(want):
            prob.append('scoring %s: %s, want %s on ...%s' % (tag, s and (s['cfg_file'], s['ckpt']), EVAL_W, want))
    if prob:
        return dict(problem='; '.join(prob))
    v = W.read(lines, job, row, seed)
    if 'problem' not in v:
        v['scorings'] = [dict(name='r%d' % (i + 1), wandb=w) for i, w in enumerate(v['wandb'])]
        v['first_run'] = p['first_run']
    return v


def new_value(target, row, job, out_dir, lines=None, seed=SEED):
    """dict(car=(bev, 3d), spread, scorings) of a row trained at `seed`, or dict(problem=...)."""
    lines = lines if lines is not None else K.log_lines(job)
    if target == 'W':
        v = waymo_value(lines, job, row, seed)
    elif target == 'K':
        v = K.value(K.parse(lines), row, job, seed)
    elif target == 'L40':
        how, tcfg, scfg = LY.plan('L40', row)[0]
        p = LY.parse(lines)
        if p['train'] is None or p['train']['cfg_file'] != tcfg:
            return dict(problem='training log of %s is not train.py on %s' % (job, tcfg))
        v = LY.value(p, 'L40', row, job, how, tcfg, scfg, seed)
    else:
        _, table, entries, s_lines, sj = PS.inputs(target, row, job, out_dir)
        v = PS.value(target, row, job, lines, table, entries, s_lines, sj, seed)
        if 'problem' not in v:
            v = dict(car=v['rule_a'], spread=None, scorings=[dict(name=v['scoring'], wandb=v['wandb'])])
    return v


def old_value(target, row, root=R98):
    """The seed-666 value as item 98 recorded it (its job number checked where the record holds one)."""
    if target == 'W':
        return tuple(json.load(open(root / ('item98_W_%s.json' % row)))['car'])
    name = 'item98_%s_%s%s.json' % (target, row, '_read' if target in ('P64', 'PGT') else '')
    d = json.load(open(root / name))
    if int(d['row_job']) != TWIN[(target, row)] or 'problem' in d:
        raise ValueError('%s is not the record of %s' % (name, TWIN[(target, row)]))
    return tuple(d['row_value']['rule_a' if target in ('P64', 'PGT') else 'car'])


def jobs(out_dir):
    res = {}
    for line in open(Path(out_dir) / 'jobs.tsv'):
        f = line.split()
        if len(f) == 3 and not line.startswith('#'):
            key = (f[0], f[1])
            if key not in TWIN or key in res or int(f[2]) == TWIN[key]:
                raise ValueError('bad jobs.tsv line: %s' % line.strip())
            res[key] = int(f[2])
    return res


def finished(out_dir, job):
    """True once the row's wrap has written its end mark (training, scorings and rule A are over, whatever their result)."""
    return (Path(out_dir) / 'done' / str(job)).exists()


def parse_summary(text):
    """{(row, scoring, suffix, job): dict(bev, d3, rc, wandb, stats)} of an item-109 summary.txt."""
    res = {}
    for line in text.split('\n'):
        f = line.split()
        m = re.match(r'(O|P|L|C1)_(none|target)(_[a-z0-9]+)?_(\d+)$', f[0]) if len(f) == 8 else None
        if m and 'NA' not in f[1:3]:
            res[(m.group(1), m.group(2), m.group(3) or '', int(m.group(4)))] = dict(
                bev=float(f[1]), d3=float(f[2]), rc=f[5], wandb=f[6], stats=f[7])
    return res


def adabn_row(summary, row, job, v):
    """The row's `none` / `target` scorings after the procedure check; v is its as-trained value (car, spread)."""
    lo, hi = v['car'][0] - v['spread'] / 2 - 0.05, v['car'][0] + v['spread'] / 2 + 0.05
    draws = [summary.get((row, 'none', s, job)) for s in ('', '_d2')]
    good = [x for x in draws if x and x['rc'] == '0' and x['stats'] == 'no_reestimation' and lo <= x['bev'] <= hi]
    t = summary.get((row, 'target', '', job))
    if not good:
        return dict(miss='none %s outside %.3f-%.3f' % ([x and x['bev'] for x in draws], lo, hi))
    if not t or t['rc'] != '0' or not re.match(r'1000_of_\d+_train$', t['stats']):
        return dict(miss='no valid target scoring (%s)' % t)
    return dict(none=good[0], target=t)


def read(out_dir=OUT):
    J = jobs(out_dir)
    res = dict(rows={}, terms={}, missing=[])
    for (t, r), twin in TWIN.items():
        job = J.get((t, r))
        if job is None or not finished(out_dir, job):
            res['missing'].append('%s %s (%s)' % (NAMES[t], r, job))
            continue
        lines = K.log_lines(job)
        prob = twin_problems(setup(lines), setup(K.log_lines(twin)))
        v = new_value(t, r, job, out_dir, lines)
        if 'problem' in v:
            prob.append(v['problem'])
        res['rows'][t + '_' + r] = dict(job=job, twin=twin, old=old_value(t, r), run=LY.parse(lines)['first_run'],
                                        **(dict(problem='; '.join(prob)) if prob else
                                           dict(car=v['car'], spread=v['spread'], scorings=v['scorings'])))
    for t in NAMES:
        p, q = res['rows'].get(t + '_P'), res['rows'].get(t + '_L')
        if p and q and 'car' in p and 'car' in q:
            d = [(q['old'][m] - p['old'][m], q['car'][m] - p['car'][m]) for m in (0, 1)]
            res['terms'][t] = dict(bev=d[0], d3=d[1], mean=sum(d[0]) / 2, range=abs(d[0][0] - d[0][1]), word=word(d[0]))
    s = Path(out_dir) / 'adabn' / 'waymo' / 'summary.txt'
    if s.exists() and 'W' in res['terms']:
        new, old = parse_summary(s.read_text()), parse_summary(R109.read_text())
        a = {r: adabn_row(new, r, J[('W', r)], res['rows']['W_' + r]) for r in ('P', 'L')}
        res['adabn'] = dict(rows=a)
        if all('target' in x for x in a.values()):
            d = (old[('L', 'target', '', 38486)]['bev'] - old[('P', 'target', '', 38482)]['bev'],
                 a['L']['target']['bev'] - a['P']['target']['bev'])
            res['adabn'].update(bev=d, mean=sum(d) / 2, word=word(d),
                                removed=[100 * (1 - x / y) for x, y in zip(d, res['terms']['W']['bev'])])
    return res


def report(res):
    L = ['item 118: IA-SSD lattice term L - P at seeds 666 / 667, Car BEV AP_R40 at IoU 0.7']
    for k, x in res['rows'].items():
        t, r = k.split('_')
        if 'problem' in x:
            L.append('  %-11s %s %d (run %s): NOT READ: %s' % (NAMES[t], r, x['job'], x['run'], x['problem']))
        else:
            L.append('  %-11s %s  666 (%d) %.2f / %.2f   667 (%d, run %s) %.2f / %.2f   scorings %s%s' % (
                NAMES[t], r, x['twin'], *x['old'], x['job'], x['run'], *x['car'],
                ', '.join('%s %s' % (s['name'], s['wandb']) for s in x['scorings']),
                '' if x['spread'] is None else ', differ by %.2f' % x['spread']))
    if res['missing']:
        L.append('  not finished: ' + ', '.join(res['missing']))
    for t, x in res['terms'].items():
        L.append('  %-11s L - P %+.2f / %+.2f, mean %+.2f, seeds %.2f apart: %s   (3D %+.2f / %+.2f; CenterPoint %+.1f / %+.1f, '
                 '%.1f apart)' % (NAMES[t], *x['bev'], x['mean'], x['range'], x['word'], *x['d3'], *CP[t],
                                  abs(CP[t][0] - CP[t][1])))
    if len(res['terms']) == len(NAMES):
        T = res['terms'].values()
        L.append('  above on %d of 5 targets; the two seeds within 3 AP on %d of 5' % (
            sum(x['word'].startswith('above') for x in T), sum(x['range'] <= 3 for x in T)))
    a = res.get('adabn')
    if a:
        for r, x in a['rows'].items():
            L.append('  Waymo %s under AdaBN: %s' % (r, 'NOT READ: ' + x['miss'] if 'miss' in x else
                                                   'none %.2f (%s), target %.2f (%s)' % (
                                                       x['none']['bev'], x['none']['wandb'], x['target']['bev'],
                                                       x['target']['wandb'])))
        if 'bev' in a:
            L.append('  Waymo L - P under AdaBN %+.2f / %+.2f, mean %+.2f: %s; AdaBN removes %.0f %% / %.0f %% of the term' % (
                *a['bev'], a['mean'], a['word'], *a['removed']))
    return '\n'.join(L) + '\n'


def main(argv):
    miss = '--adabn-misses' in argv
    argv = [x for x in argv if x != '--adabn-misses']
    out_dir = argv[1] if len(argv) > 1 else OUT
    res = read(out_dir)
    if miss:
        print(' '.join(r for r, x in res.get('adabn', {}).get('rows', {}).items() if x.get('miss', '').startswith('none ')))
        return 0
    text = report(res)
    print(text, end='')
    (Path(out_dir) / 'item118_read.txt').write_text(text)
    (Path(out_dir) / 'item118_read.json').write_text(json.dumps(res, indent=1, default=str))
    return 1 if any('problem' in x for x in res['rows'].values()) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
