"""Item 145, IA-SSD's lattice and density terms under test-time full AdaBN on six targets at two seeds (experiments_md
20261003_05 §5 item 145; ANALYSIS: target labels train the rows and score them; the AdaBN statistics read no label).
Host python is enough (stdlib only).

    python3 analysis/item145_read.py [ROOT]          ROOT default /home/koyama/data/item145

Inputs (scripts/_item145_iassd_adabn_20261222.sh and analysis/item145_checks.py): ROOT/smoke/summary.txt (check c0),
ROOT/checks.json (c1, c2), ROOT/<T>_s<seed>/summary.txt with one log per scoring, and for Pandar64 / PandarGT the rule-A
tables protocols_{Car,Pedestrian}_<job>.txt. Writes ROOT/item145_read.{txt,json}; exit 0 only if every check passes.

Value of a scoring: Car AP_R40 at IoU 0.7, BEV (3D beside), KITTI's moderate column, all objects elsewhere; rule A on
Pandar64 (360 deg) and PandarGT (60-deg cone), as item 98. Pedestrian AP_R40 at 0.5 beside.

Checks (a scoring or row that fails one is not read):
- c0, c1, c2 as recorded by the smoke and the CPU check job; a target is read only if c1 and c2 pass for it.
- c3, per scoring log: the scoring config and the job's own epoch checkpoint (the `# ckpt` line the runner resolved), stats
  none / target, mix 1.0, no --layers / --bev_mask / --stats_point_crop, workers 0, eval_seed 1024 and the fixed-draw line,
  exit 0, Car AP present; `target`: "[adabn] statistics from 1000 of N train frames" with N as c2 counted, and 35 BN layers in
  the gap lines; `none`: no re-estimation. Rule-A targets: the scoring's rule-A line exists and its as-scored BEV / 3D equal
  the logged AP within 0.03 / 0.10. Both are printed to two decimals, and the CPU evaluator swaps the rotated-IoU kernel:
  kitti_eval_cpu.py documents ~0.03-0.08 on 3D, and 20261028_02 found BEV up to 0.015. (Until reader run 41709 it was 0.01
  on both, which refused 8 PandaSet scorings at 0.01-0.06, a rounding step and the kernel's documented gap.)
- c4, per row: |`none` BEV - the row's recorded value (items 98 / 118 / 120)| <= 1.5 AP.

Readings, per target and seed k: the lattice term d = L - P (not Lyft-64) and the density term d = O - C1, from the `none`
scorings (d_N, as trained) and the `target` scorings (d_A, under AdaBN) of the same fixed draw; the change D = d_A - d_N; the
share removed -D / d_N, flagged where |d_N| < 2 AP. A row whose `target` BEV is under half its `none` "collapses" (item 53):
its terms get no share and no word. Two seeds:
- R1, the term under AdaBN, item 118's words (mean >= +2 and both > 0 "above", <= -2 and both < 0 "below", |mean| < 2
  "within 2 AP", else "not interpreted"; "provisional" where 2 <= |mean| < 4; "sign only" where the seeds differ by > 3 AP).
  The same words for d_N beside.
- R2, AdaBN's change, item 99's rule: mean of D <= -2 with both < 0 "AdaBN lowers the term", >= +2 with both > 0 "raises",
  else "within resolution".
Beside: per row X_target - X_none (|delta O| > 1 flagged), the recorded as-trained terms (Table 4), item 109's unseeded seed-666
values, CenterPoint's seed-666 terms under AdaBN (items 42a, 100).
"""
import json
import re
import sys
from pathlib import Path

ROOT = '/home/koyama/data/item145'
A = 'cfgs/da-ieee-access-analysis/item98/'
EVAL_SEED, LAYERS, NONE_TOL, AS_SCORED_TOL = 1024, 35, 1.5, (0.03, 0.10)   # as-scored tolerance: BEV, 3D
ORDER = ['W', 'L64', 'K', 'L40', 'P64', 'PGT']
NAMES = {'W': 'Waymo', 'L64': 'Lyft-64', 'K': 'KITTI', 'L40': 'Lyft-40', 'P64': 'PandaSet-64', 'PGT': 'PandaSet-GT'}
EPOCH = {'W': 7, 'K': 152, 'L40': 30, 'L64': 30, 'P64': 115, 'PGT': 115}
RULE_A = {'P64', 'PGT'}
ROWS = {t: ['O', 'C1'] if t == 'L64' else ['O', 'P', 'L', 'C1'] for t in ORDER}
JOBS = {  # (target, seed): {row: training job}; seed 666 item 98, seed 667 items 118 (P, L) and 120 (O, C1)
    ('W', 666): dict(O=38380, P=38482, L=38486, C1=38483), ('W', 667): dict(O=39781, P=39299, L=39300, C1=39785),
    ('K', 666): dict(O=38484, P=38538, L=38541, C1=38544), ('K', 667): dict(O=39788, P=39306, L=39307, C1=39791),
    ('L40', 666): dict(O=38489, P=38545, L=38546, C1=38547), ('L40', 667): dict(O=39797, P=39302, L=39303, C1=39789),
    ('L64', 666): dict(O=38490, C1=38522), ('L64', 667): dict(O=39809, C1=39804),
    ('P64', 666): dict(O=38487, P=38612, L=38611, C1=38610), ('P64', 667): dict(O=39783, P=39301, L=39298, C1=39786),
    ('PGT', 666): dict(O=38488, P=38581, L=38582, C1=38585), ('PGT', 667): dict(O=39784, P=39304, L=39305, C1=39790)}
_K = 'pb-kitti2kitti-fovcrop-noros-zshift.yaml'
CFG = {  # scoring config per (target, row), item 98's
    **{('W', r): A + 'iassd-x4-pb-evalonly-on-waymo.yaml' for r in 'O P L C1'.split()},
    ('K', 'O'): A + 'iassd-x4-sourceonly-recount-' + _K, ('K', 'P'): A + 'iassd-x4-ringpattern-' + _K,
    ('K', 'L'): A + 'iassd-x4-latcount-' + _K, ('K', 'C1'): A + 'iassd-x4-density-' + _K,
    ('L40', 'O'): A + 'iassd-x4-oracle-pb-lyft40.yaml',
    **{('L40', r): A + 'iassd-x4-pb-evalonly-on-lyft40.yaml' for r in 'P L C1'.split()},
    ('L64', 'O'): A + 'iassd-x4-oracle-pb-lyft64.yaml', ('L64', 'C1'): A + 'iassd-x4-global-recount-pb-lyft64.yaml',
    **{('P64', r): A + 'iassd-x4-pb-evalonly-on-pandar64.yaml' for r in 'O P L C1'.split()},
    ('PGT', 'O'): A + 'iassd-x4-oracle-pb-pandargt.yaml', ('PGT', 'P'): A + 'iassd-x4-lattice-pb-pandargt.yaml',
    ('PGT', 'L'): A + 'iassd-x4-latcount-pb-pandargt.yaml', ('PGT', 'C1'): A + 'iassd-x4-density-pb-pandargt.yaml'}
RECORDED = {  # Car BEV as recorded (items 98 / 118 / 120 tables), the c4 reference
    ('W', 666): dict(O=64.45, P=49.87, L=58.59, C1=60.51), ('W', 667): dict(O=64.44, P=46.71, L=58.62, C1=60.58),
    ('K', 666): dict(O=79.58, P=67.68, L=69.44, C1=73.96), ('K', 667): dict(O=85.16, P=70.36, L=71.44, C1=72.07),
    ('L40', 666): dict(O=78.38, P=67.17, L=68.89, C1=68.47), ('L40', 667): dict(O=78.47, P=65.56, L=68.55, C1=69.12),
    ('L64', 666): dict(O=64.14, C1=55.36), ('L64', 667): dict(O=64.24, C1=55.59),
    ('P64', 666): dict(O=81.83, P=60.24, L=74.58, C1=72.19), ('P64', 667): dict(O=81.75, P=57.90, L=75.04, C1=72.08),
    ('PGT', 666): dict(O=82.15, P=68.98, L=74.81, C1=61.76), ('PGT', 667): dict(O=82.12, P=65.36, L=72.03, C1=60.23)}
# Table 4's as-trained terms (items 118 / 120: lattice L - P, density O - C1 at seeds 666 / 667), beside.
TABLE4 = {'lattice': {'W': (8.71, 11.91), 'K': (1.76, 1.08), 'L40': (1.72, 2.99), 'P64': (14.34, 17.14), 'PGT': (5.83, 6.67)},
          'density': {'W': (3.9433, 3.8560), 'L64': (8.7810, 8.6547), 'K': (5.6222, 13.0888), 'L40': (9.9090, 9.3563),
                      'P64': (9.64, 9.67), 'PGT': (20.39, 21.89)}}
# Item 109 (seed 666, unseeded draw; item 118 seed 667 Waymo lattice) under AdaBN, beside: (as trained, AdaBN).
ITEM109 = {('lattice', 'W', 666): (8.71, 5.46), ('density', 'W', 666): (3.94, 5.45), ('density', 'K', 666): (5.62, 7.00),
           ('lattice', 'W', 667): (11.91, 5.7)}
# CenterPoint, seed 666, Car BEV: (as trained, AdaBN) (item 42a; PandarGT item 100), beside.
CP = {('lattice', 'W'): (35.80, 2.69), ('density', 'W'): (7.85, 3.43), ('lattice', 'K'): (48.33, 8.62),
      ('density', 'K'): (22.12, 1.42), ('lattice', 'L40'): (20.68, 3.96), ('density', 'L40'): (12.58, 3.71),
      ('lattice', 'P64'): (35.86, 5.04), ('density', 'P64'): (19.24, 3.31), ('lattice', 'PGT'): (18.76, 5.06),
      ('density', 'PGT'): (38.29, 16.22)}
TERMS = {'lattice': ('L', 'P'), 'density': ('O', 'C1')}
ROW_RE = re.compile(r'^(\S+)\s+([\d.]+) /\s+([\d.]+)\s+([\d.]+) /\s+([\d.]+)\s*$')   # pandaset_eval_protocols table line


def label(row, scoring, job):
    return '%s_%s_%s' % (row, scoring, job)


def parse_summary(path):
    """({label: dict(bev, d3, pbev, p3d, exit, wandb, stats)}, {row: ckpt}, {row: cfg}) from a runner summary."""
    out, ckpt, cfg = {}, {}, {}
    for line in open(path):
        f = line.split()
        if line.startswith('# ckpt ') and len(f) >= 7:
            ckpt[f[2]], cfg[f[2]] = f[4], f[6]
            continue
        if line.startswith('#') or len(f) != 8:
            continue
        num = lambda x: None if x == 'NA' else float(x)  # noqa: E731
        out[f[0]] = dict(bev=num(f[1]), d3=num(f[2]), pbev=num(f[3]), p3d=num(f[4]), exit=int(f[5]), wandb=f[6], stats=f[7])
    return out, ckpt, cfg


def as_scored_ok(c, e):
    """Check c3 for a rule-A target: the CPU table's as-scored BEV / 3D (c[0], c[1]) against the logged AP (e)."""
    return abs(c[0] - e['bev']) <= AS_SCORED_TOL[0] + 1e-9 and abs(c[1] - e['d3']) <= AS_SCORED_TOL[1] + 1e-9


def parse_protocols(path):
    """{label: (as_scored BEV, as_scored 3D, rule A BEV, rule A 3D)}."""
    out = {}
    if Path(path).exists():
        for line in open(path):
            m = ROW_RE.match(line.rstrip())
            if m:
                out[m.group(1)] = tuple(float(m.group(i)) for i in range(2, 6))
    return out


def arg(text, key):
    m = re.search(r'INFO\]\s+%s\s+(\S+)\s*$' % re.escape(key), text, re.M)
    return m.group(1) if m else None


def check_log(text, cfg, ckpt, stats, n_train):
    """Problems of one scoring log (check c3)."""
    bad = []
    want = dict(cfg_file=cfg, ckpt=ckpt, stats=stats, mix='1.0', layers='None', bev_mask='none', stats_point_crop='none',
                workers='0', eval_seed=str(EVAL_SEED))
    for k, v in want.items():
        got = arg(text, k)
        if k == 'ckpt' and got is not None:
            got = got.replace('/storage/', '/home/koyama/data/')
        if got != v:
            bad.append('%s %s, want %s' % (k, got, v))
    if '[adabn] eval draw fixed: numpy, random and torch seeded %d before the evaluation pass, workers 0' % EVAL_SEED \
            not in text:
        bad.append('no fixed-draw line')
    m = re.search(r'\[adabn\] statistics from (\d+) of (\d+) train frames', text)
    if stats == 'target':
        if not m or int(m.group(1)) != 1000 or (n_train is not None and int(m.group(2)) != n_train):
            bad.append('statistics line %s, want 1000 of %s train frames' % (m and m.group(0), n_train))
        layers = sum(int(x) for x in re.findall(r'\[adabn\] BN gap \S+\s+layers=\s*(\d+)', text))
        if layers != LAYERS:
            bad.append('%d BN layers re-estimated, want %d' % (layers, LAYERS))
    elif m or '[adabn] BN gap' in text:
        bad.append('`none` re-estimated statistics')
    return bad


def word118(d):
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


def word99(d):
    m = sum(d) / len(d)
    if m <= -2 and max(d) < 0:
        return 'AdaBN lowers the term'
    if m >= 2 and min(d) > 0:
        return 'AdaBN raises the term'
    return 'within resolution'


def read_group(root, t, seed, n_train):
    """{row: dict(none=..., target=...)} of the rows that pass, and {row: [problems]} of the rest."""
    d = Path(root) / ('%s_s%d' % (t, seed))
    jobs, rows, problems = JOBS[(t, seed)], {}, {}
    if not (d / 'summary.txt').exists():
        return rows, {r: ['no summary'] for r in ROWS[t]}
    summ, ckpt, cfg = parse_summary(d / 'summary.txt')
    prot = {}
    if t in RULE_A:
        car, ped = {}, {}
        for f in sorted(d.glob('protocols_Car_*.txt')):
            car.update(parse_protocols(f))
        for f in sorted(d.glob('protocols_Pedestrian_*.txt')):
            ped.update(parse_protocols(f))
        prot = dict(car=car, ped=ped)
    for r in ROWS[t]:
        j, bad, val = jobs[r], [], {}
        if r not in ckpt:
            problems[r] = ['no resolved checkpoint (row skipped by the runner)']
            continue
        if cfg[r] != CFG[(t, r)]:
            bad.append('scored with %s, want %s' % (cfg[r], CFG[(t, r)]))
        if not ckpt[r].endswith('/checkpoint_epoch_%d.pth' % EPOCH[t]):
            bad.append('checkpoint %s is not epoch %d' % (ckpt[r], EPOCH[t]))
        for s in ('none', 'target'):
            lab = label(r, s, j)
            e = summ.get(lab)
            if e is None:
                bad.append('%s: no scoring' % lab)
                continue
            if e['exit'] != 0 or e['bev'] is None:
                bad.append('%s: exit %s, Car BEV %s' % (lab, e['exit'], e['bev']))
                continue
            logf = d / (lab + '.log')
            text = logf.read_text(errors='replace').replace('\r', '\n') if logf.exists() else ''
            bad += ['%s: %s' % (lab, x) for x in check_log(text, CFG[(t, r)], ckpt[r], s, n_train)]
            v = dict(bev=e['bev'], d3=e['d3'], pbev=e['pbev'], p3d=e['p3d'], wandb=e['wandb'])
            if t in RULE_A:
                c, p = prot['car'].get(lab), prot['ped'].get(lab)
                if c is None:
                    bad.append('%s: no rule-A line' % lab)
                    continue
                if not as_scored_ok(c, e):
                    bad.append('%s: as-scored %.2f / %.2f, logged %.2f / %.2f' % (lab, c[0], c[1], e['bev'], e['d3']))
                v.update(as_scored=(e['bev'], e['d3']), bev=c[2], d3=c[3], pbev=p and p[2], p3d=p and p[3])
            val[s] = v
        if 'none' in val and abs(val['none']['bev'] - RECORDED[(t, seed)][r]) > NONE_TOL:
            bad.append('c4: none %.2f, recorded %.2f (tolerance %.1f)' % (val['none']['bev'], RECORDED[(t, seed)][r],
                                                                          NONE_TOL))
        if bad:
            problems[r] = bad
        else:
            val['collapses'] = val['target']['bev'] < 0.5 * val['none']['bev']
            rows[r] = val
    return rows, problems


def terms(t, rows_by_seed):
    """Per term: per seed d_N, d_A, D, share (or the reason none is formed), and the two-seed words."""
    out = {}
    for term, (a, b) in TERMS.items():
        if a not in ROWS[t] or b not in ROWS[t]:
            continue
        per, ok = {}, True
        for seed in (666, 667):
            rows = rows_by_seed[seed]
            if a not in rows or b not in rows:
                per[seed] = dict(missing=[x for x in (a, b) if x not in rows])
                ok = False
                continue
            dn = rows[a]['none']['bev'] - rows[b]['none']['bev']
            da = rows[a]['target']['bev'] - rows[b]['target']['bev']
            col = [x for x in (a, b) if rows[x]['collapses']]
            e = dict(d_N=dn, d_A=da, D=da - dn, d_N_3d=rows[a]['none']['d3'] - rows[b]['none']['d3'],
                     d_A_3d=rows[a]['target']['d3'] - rows[b]['target']['d3'], collapses=col,
                     share=None if col or dn == 0 else (dn - da) / dn, small_denominator=abs(dn) < 2)
            per[seed] = e
            ok = ok and not col
        res = dict(per_seed=per)
        if ok:
            res['R1'] = word118([per[s]['d_A'] for s in (666, 667)])
            res['R1_none'] = word118([per[s]['d_N'] for s in (666, 667)])
            res['R2'] = word99([per[s]['D'] for s in (666, 667)])
            sh = [per[s]['share'] for s in (666, 667) if not per[s]['small_denominator']]
            res['mean_share'] = sum(sh) / 2 if len(sh) == 2 else None
        else:
            res['R1'] = res['R2'] = 'not read: ' + '; '.join(
                's%d %s' % (s, ('collapses ' + '/'.join(per[s]['collapses'])) if per[s].get('collapses')
                            else 'missing ' + '/'.join(per[s].get('missing', []))) for s in (666, 667)
                if per[s].get('collapses') or per[s].get('missing'))
        out[term] = res
    return out


def f2(x, sign=True):
    return 'n.a.' if x is None else (('%+.2f' if sign else '%.2f') % x)


def report(root=ROOT):
    root = Path(root)
    lines, problems = [], {}
    smoke = root / 'smoke' / 'summary.txt'
    c0 = [l[2:].strip() for l in open(smoke) if l.startswith('# c0 ')] if smoke.exists() else []
    c0_ok = bool(c0) and c0[-1].startswith('c0 PASS')
    if not c0_ok:
        problems['c0'] = c0 or ['no smoke summary']
    lines.append('item 145 read: IA-SSD lattice / density terms under full AdaBN, fixed test-time draw (seed %d)' % EVAL_SEED)
    lines.append('c0: %s' % (c0[-1] if c0 else 'MISSING'))
    chk = json.load(open(root / 'checks.json')) if (root / 'checks.json').exists() else {}
    result = dict(c0=c0, targets={})
    for t in ORDER:
        c = chk.get(t, {})
        if not (c.get('c1', {}).get('pass') and c.get('c2', {}).get('pass')):
            problems[t] = ['c1 / c2 not passed: %s' % json.dumps({k: c.get(k) for k in ('c1', 'c2')})[:300]]
            lines.append('\n%s: NOT READ (c1 / c2)' % NAMES[t])
            continue
        rows_by_seed = {}
        for seed in (666, 667):
            rows, prob = read_group(root, t, seed, c.get('n_train'))
            rows_by_seed[seed] = rows
            for r, p in prob.items():
                problems['%s s%d %s' % (t, seed, r)] = p
        tr = terms(t, rows_by_seed)
        result['targets'][t] = dict(rows={s: rows_by_seed[s] for s in (666, 667)}, terms=tr)
        lines.append('\n%s (%s; rows %s)' % (NAMES[t], 'rule A' if t in RULE_A else 'as scored', ' '.join(ROWS[t])))
        lines.append('  row seed job   none BEV / 3D    target BEV / 3D   X_t - X_n   Ped none / target   recorded   W&B')
        for seed in (666, 667):
            for r in ROWS[t]:
                j = JOBS[(t, seed)][r]
                v = rows_by_seed[seed].get(r)
                if v is None:
                    lines.append('  %-3s %d %d  NOT READ: %s' % (r, seed, j, '; '.join(problems.get('%s s%d %s' % (t, seed, r), []))))
                    continue
                n, g = v['none'], v['target']
                flag = (' COLLAPSES' if v['collapses'] else '') + (' |dO|>1' if r == 'O' and abs(g['bev'] - n['bev']) > 1 else '')
                lines.append('  %-3s %d %d  %6.2f / %6.2f   %6.2f / %6.2f   %+6.2f   %s / %s   %6.2f   %s / %s%s'
                             % (r, seed, j, n['bev'], n['d3'], g['bev'], g['d3'], g['bev'] - n['bev'], f2(n['pbev'], False),
                                f2(g['pbev'], False), RECORDED[(t, seed)][r], n['wandb'], g['wandb'], flag))
        for term, res in tr.items():
            lines.append('  %s (%s - %s):' % (term, *TERMS[term]))
            for seed in (666, 667):
                e = res['per_seed'][seed]
                if 'missing' in e:
                    lines.append('    s%d: not read (missing %s)' % (seed, '/'.join(e['missing'])))
                    continue
                lines.append('    s%d: as trained %s, AdaBN %s, change %s, share removed %s%s%s; 3D %s / %s; Table 4 %s'
                             % (seed, f2(e['d_N']), f2(e['d_A']), f2(e['D']),
                                'n.a.' if e['share'] is None else '%.0f %%' % (100 * e['share']),
                                ' (denominator under 2 AP)' if e['small_denominator'] else '',
                                (' (collapses: %s)' % '/'.join(e['collapses'])) if e['collapses'] else '',
                                f2(e['d_N_3d']), f2(e['d_A_3d']), f2(TABLE4[term].get(t, (None, None))[seed - 666])))
            lines.append('    R1 term under AdaBN: %s (as trained, same draw: %s); R2: %s; mean share %s'
                         % (res['R1'], res.get('R1_none', 'n.a.'), res['R2'],
                            'n.a.' if res.get('mean_share') is None else '%.0f %%' % (100 * res['mean_share'])))
            for seed in (666, 667):
                if (term, t, seed) in ITEM109:
                    lines.append('    beside, item 109 / 118 unseeded s%d: %+.2f -> %+.2f' % (seed, *ITEM109[(term, t, seed)]))
            if (term, t) in CP:
                tn, ta = CP[(term, t)]
                lines.append('    beside, CenterPoint s666: %+.2f -> %+.2f (%.0f %% removed)' % (tn, ta, 100 * (tn - ta) / tn))
    lines.append('\nproblems: %s' % ('none' if not problems else ''))
    for k, v in problems.items():
        lines.append('  %s: %s' % (k, '; '.join(v)))
    result['problems'] = problems
    text = '\n'.join(lines) + '\n'
    (root / 'item145_read.txt').write_text(text)
    json.dump(result, open(root / 'item145_read.json', 'w'), indent=1, default=str)
    print(text)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(report(sys.argv[1] if len(sys.argv) > 1 else ROOT))
