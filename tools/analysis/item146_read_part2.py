"""experiments_md T05 §5 item 146 reader, part 2 (W->L_40): the method rule's rows for a denser source, lattice thinning to
Lyft-40's lattice (method, rule M5) and its equal-density control (ANALYSIS), two seeds each, scored on Lyft-40 val as
trained and under full AdaBN by scripts/_item146_part2_evals_20261222.sh. Readings fixed in T05 before any part-2 score.

R3, per seed s (666 / 667), Car BEV AP_R40 at IoU 0.7 on Lyft-40 val:
  - method - source-only under AdaBN: d_s = lattice(AdaBN) - O2(AdaBN), O2's values from part 1 (read_item146.json, R2);
  - lattice - equal-density control under AdaBN, and the same as trained beside (claim (ii) compares as trained).
  Words: the paper's III-C rule as items 118 / 145 read it (item145_read.word118): "within 2 AP" if |mean| < 2; "above" /
  "below" if |mean| >= 2 with the same sign at both seeds, ", provisional" when 2 <= |mean| < 4, ", sign only" when the
  seeds differ by more than 3; otherwise "not interpreted".
  Beside: method - source-only as trained, the share of the gap to the Lyft-40 oracle O_L40 that the method closes,
  (method - O2) / (O_L40 - O2), as trained and under AdaBN, and 3D.
Checks, or nothing is read: part 1 read (its checks passed and R2 read); this job's three procedure checks within 0.05;
every row with a Car block of three equal columns, `target` rows logging 1,000 TRAIN frames, `none` rows none.

    python3 analysis/item146_read_part2.py <eval job> <lattice s666> <lattice s667> <eq s666> <eq s667> [ROOT]
writes ROOT/read_item146_part2.{json,txt}; ROOT /home/koyama/data/item146 (part 1's read_item146.json is read from it).
"""
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))
import make_item146_configs as m146  # noqa: E402
import item146_read as R  # noqa: E402
from item42_collect import read_log  # noqa: E402

ROOT = Path('/home/koyama/data/item146')
SEEDS = R.SEEDS


def word118(d):
    """The III-C words exactly as analysis/item145_read.py's word118 (copied so this reader imports no numpy)."""
    m = sum(d) / len(d)
    if abs(m) < 2:
        w = 'within 2 AP'
    elif m >= 2 and min(d) > 0:
        w = 'above'
    elif m <= -2 and max(d) < 0:
        w = 'below'
    else:
        return 'not interpreted'
    if 2 <= abs(m) < 4:
        w += ', provisional'
    if max(d) - min(d) > 3:
        w += ', sign only'
    return w


def diff(a, b):
    return [None if x is None or y is None else x - y for x, y in zip(a, b)]


def said(d):
    return 'not read (missing row)' if None in d else word118(d)


def share(m, s, o):
    return [None if x is None or y is None else (x - y) / (z - y) for x, y, z in zip(m, s, o)]


def r3(rows, jobs, p1):
    """jobs: {(kind, seed): train job}; p1: part 1's R2 dict (as_trained / adabn per seed)."""
    tag = lambda k, st, s: 'i146p2_%s_%s_s%d_%d' % (k, st, s, jobs[(k, s)])  # noqa: E731
    v = {(k, st): [rows[tag(k, st, s)]['bev07'] for s in SEEDS] for k in (m146.LAT, m146.EQ) for st in ('none', 'target')}
    v3 = {(k, st): [rows[tag(k, st, s)]['d307'] for s in SEEDS] for k in (m146.LAT, m146.EQ) for st in ('none', 'target')}
    o2_none, o2_ada = p1['as_trained'], p1['adabn']
    oracle = [R.ORACLE[s] for s in SEEDS]
    d_method = diff(v[(m146.LAT, 'target')], o2_ada)
    d_lc_ada = diff(v[(m146.LAT, 'target')], v[(m146.EQ, 'target')])
    d_lc_tr = diff(v[(m146.LAT, 'none')], v[(m146.EQ, 'none')])
    d_method_tr = diff(v[(m146.LAT, 'none')], o2_none)
    return dict(
        lattice=dict(as_trained=v[(m146.LAT, 'none')], adabn=v[(m146.LAT, 'target')],
                     as_trained_3d=v3[(m146.LAT, 'none')], adabn_3d=v3[(m146.LAT, 'target')]),
        control=dict(as_trained=v[(m146.EQ, 'none')], adabn=v[(m146.EQ, 'target')],
                     as_trained_3d=v3[(m146.EQ, 'none')], adabn_3d=v3[(m146.EQ, 'target')]),
        source_only=dict(as_trained=o2_none, adabn=o2_ada), oracle=oracle,
        method_minus_source_only_adabn=dict(d=d_method, word=said(d_method)),
        method_minus_source_only_as_trained=dict(d=d_method_tr, word=said(d_method_tr)),
        lattice_minus_control_adabn=dict(d=d_lc_ada, word=said(d_lc_ada)),
        lattice_minus_control_as_trained=dict(d=d_lc_tr, word=said(d_lc_tr)),
        gap_share_as_trained=share(v[(m146.LAT, 'none')], o2_none, oracle),
        gap_share_adabn=share(v[(m146.LAT, 'target')], o2_ada, oracle),
        wandb={'%s %s s%d' % (k, st, s): rows[tag(k, st, s)]['wandb'] for k in (m146.LAT, m146.EQ)
               for st in ('none', 'target') for s in SEEDS})


def main(job, lat, eq, root=ROOT):
    root = Path(root)
    jobs = {(m146.LAT, 666): lat[0], (m146.LAT, 667): lat[1], (m146.EQ, 666): eq[0], (m146.EQ, 667): eq[1]}
    p1_path = root / 'read_item146.json'
    p1 = json.load(open(p1_path)) if p1_path.exists() else None
    p1_ok = bool(p1) and all(c['passed'] for c in p1['checks']) and not p1['R2']['word'].startswith('NOT READ')
    ids = R.wandb_ids(job)
    rows = {}
    for tag, cfg, tjob, epoch, stats in m146.rows2(lat, eq):
        got = read_log((R.outdir(tag, cfg, epoch), 'log_adabn_*.txt', None))
        rows[tag] = dict(cfg=cfg, train_job=tjob, stats=stats, wandb=ids.get(tag), ok=R.row_ok(got, stats),
                         bev07=got['bev07'] if got else None, d307=got['d307'] if got else None,
                         emh=got['bev07_emh'] if got else None, stat_line=got['stats'] if got else None)
    checks = []
    for tag, _, _, _, stats, logged in m146.CHECKS:
        x = rows[tag]['bev07']
        checks.append(dict(tag=tag, value=x, logged=logged, passed=rows[tag]['ok'] and x is not None and abs(x - logged) <= R.TOL))
    blocked = [t for t, r in rows.items() if not r['ok']]
    blocked += [] if all(c['passed'] for c in checks) else ['procedure checks']
    blocked += [] if p1_ok else ['part 1 not read (%s)' % p1_path]
    out = dict(eval_job=job, train_jobs={'%s s%d' % k: j for k, j in jobs.items()}, checks=checks, rows=rows,
               blocked=blocked, part1=str(p1_path))
    if not blocked:
        out['R3'] = r3(rows, jobs, p1['R2'])
    json.dump(out, open(root / 'read_item146_part2.json', 'w'), indent=1, default=str)
    f = lambda v: '--' if v is None else '%.2f' % v  # noqa: E731
    pair = lambda xs: ' / '.join(f(x) for x in xs)  # noqa: E731
    lines = ['item 146 part 2, eval job %s: W->L_40, Lyft-40 val, Car BEV AP_R40 IoU 0.7 (3D beside), seeds 666 / 667' % job,
             'train jobs: lattice %d / %d, equal-density control %d / %d' % (lat[0], lat[1], eq[0], eq[1]), '', 'checks:']
    lines += ['  %s: %s (logged %.4f) -> %s' % (c['tag'], f(c['value']), c['logged'], c['passed']) for c in checks]
    if blocked:
        lines += ['', 'NOT READ: %s' % ', '.join(blocked)]
    else:
        r = out['R3']
        lines += ['', 'R3:',
                  '  lattice: as trained %s, AdaBN %s (3D %s, %s)' % (pair(r['lattice']['as_trained']), pair(r['lattice']['adabn']),
                                                                    pair(r['lattice']['as_trained_3d']), pair(r['lattice']['adabn_3d'])),
                  '  control: as trained %s, AdaBN %s (3D %s, %s)' % (pair(r['control']['as_trained']), pair(r['control']['adabn']),
                                                                    pair(r['control']['as_trained_3d']), pair(r['control']['adabn_3d'])),
                  '  source-only O2: as trained %s, AdaBN %s; oracle %s' % (pair(r['source_only']['as_trained']),
                                                                          pair(r['source_only']['adabn']), pair(r['oracle']))]
        for k in ('method_minus_source_only_adabn', 'method_minus_source_only_as_trained', 'lattice_minus_control_adabn',
                  'lattice_minus_control_as_trained'):
            d = r[k]['d']
            lines.append('  %s: d %s (mean %s) -> %s' % (k, pair(d), f(None if None in d else sum(d) / 2), r[k]['word']))
        lines += ['  gap share as trained %s, under AdaBN %s' % (pair(r['gap_share_as_trained']), pair(r['gap_share_adabn'])),
                  '  W&B: %s' % r['wandb']]
    (root / 'read_item146_part2.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    missing = [t for t, x in rows.items() if x['wandb'] is None]
    if missing:
        print('no W&B ID for %d rows: %s' % (len(missing), missing))
    return 0 if not blocked and not missing else 1


if __name__ == '__main__':
    a = sys.argv[1:]
    sys.exit(main(a[0], [int(a[1]), int(a[2])], [int(a[3]), int(a[4])], a[5] if len(a) > 5 else ROOT))
