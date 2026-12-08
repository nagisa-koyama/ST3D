"""Item 115's reader (experiments_md 20261003_05 §5 item 115; rows in analysis/item115_rows.py). Standard library only.

    python3 analysis/item115_read.py --out /home/koyama/data/item115 [--json PATH]

Reads $OUT/status.txt ("tag exit ckpt"), each row's $OUT/logs/<tag>.log and $OUT/rulea_Car.txt (PandaSet rows), checks every
row, then gives the readings fixed in T05 before any number. Car BEV AP_R40 at IoU 0.7 (KITTI moderate in the camera FOV;
PandaSet rows under rule A, PandarGT in its cone); 3D and IoU 0.5 beside.

  - A target is read only if its procedure check (O seed 666 as saved, through the same path) reproduces Table S1's oracle
    cell within 0.05. A term is read only if both its rows pass at both seeds.
  - term_A = (minuend - subtrahend) under AdaBN, paired by seed. Word: Table S1's rule (item 113's word_term): |mean| >= 2
    with one sign -> detected; seeds more than 3 apart -> "sign only" and the row is printed per seed (III-C: unstable).
  - Where Table S1 reads the term as trained (|mean| >= 2, one sign), r = mean(term_A) / mean(as trained) in item 113's
    classes: r <= 1/3 "most of the term goes under AdaBN", r >= 2/3 "most of the term stays", between "AdaBN removes part",
    r < 0 "reverses", r > 1 "grows"; the removed share 1 - r beside. Where Table S1 does not read it, a term detected under
    AdaBN is flagged "appears under AdaBN".
  - Beside: each oracle's change under AdaBN (flagged above 1 AP), term_A in 3D and at IoU 0.5.
Exit 1 if any target or term found on disk is not read. Tests: tests/test_item115.py.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item115_rows as R  # noqa: E402
from item113_read import ORACLE, mean, parse_log, share_word, word_term  # noqa: E402

STATS_FRAMES = 1000
ORACLE_FLAG = 1.0
# Terms: name -> (minuend row, subtrahend row), as Table S1 forms them.
TERMS = [('pitch', 'O', 'R5'), ('box scale', 'O', 'R6'), ('range', 'O', 'R7'), ('random drop', 'O', 'R7r'),
         ('range selectivity', 'R7r', 'R7'), ('background', 'O', 'R9'), ('side LiDARs', 'O', 'RS'),
         ('weak returns', 'O', 'R11'), ('weak-return random cut', 'O', 'R11r')]
# Table S1 as printed (supplement_en.tex, Car BEV AP_R40 at 0.7, mean of the two seeds' contributions); a target without
# the row has no entry. Two-seed means from the per-seed values where the table's comment gives them.
AS_TRAINED = {
    'kitti': {'pitch': -0.88, 'box scale': 37.205, 'range': -0.86, 'weak returns': 0.17, 'weak-return random cut': -0.03},
    'waymo': {'pitch': 0.395, 'box scale': 0.54, 'range': 2.595, 'random drop': 1.85, 'range selectivity': 0.75,
              'background': 3.71, 'side LiDARs': 0.055, 'weak returns': 0.02, 'weak-return random cut': 0.13},
    'p64': {'pitch': 0.08, 'box scale': 0.13, 'range': 3.215, 'random drop': 0.85, 'range selectivity': 2.4,
            'background': 0.10, 'weak returns': 0.35, 'weak-return random cut': 0.00},
    'l64': {'pitch': 3.02, 'box scale': 0.56, 'range': 3.45, 'random drop': 2.18, 'range selectivity': 1.27},
    'l40': {'pitch': 2.66, 'box scale': -0.31, 'range': 1.99},
    'pgt': {'pitch': 1.57, 'box scale': 0.305, 'range': 15.085, 'random drop': 10.8, 'range selectivity': 4.3,
            'background': 0.54},
}
# The terms Table S1 reads as trained (|mean| >= 2 with one sign at two seeds).
READ_AS_TRAINED = {('kitti', 'box scale'), ('waymo', 'range'), ('waymo', 'background'), ('p64', 'range'),
                   ('p64', 'range selectivity'), ('l64', 'pitch'), ('l64', 'range'), ('l64', 'random drop'),
                   ('l40', 'pitch'), ('pgt', 'range'), ('pgt', 'random drop'), ('pgt', 'range selectivity')}


def parse_rule_a(text):
    """{tag: {'car': (bev, 3d), 'car05': (bev, 3d)}} from pandaset_eval_protocols.py (as_scored rule_A [--iou05])."""
    out = {}
    for ln in text.splitlines():
        f = ln.split(None, 1)
        if not f or not f[0].startswith('i115_') or len(f) < 2 or 'no predictions' in f[1]:
            continue
        strict, _, loose = f[1].partition('IoU 0.5:')
        nums = [float(x) for x in re.findall(r'-?\d+\.\d+', strict)]
        nl = [float(x) for x in re.findall(r'-?\d+\.\d+', loose)]
        if len(nums) != 4 or (loose and len(nl) != 4):
            continue
        out[f[0]] = {'car': (nums[2], nums[3])}
        if nl:
            out[f[0]]['car05'] = (nl[2], nl[3])
    return out


def load(out_dir):
    out_dir = Path(out_dir)
    status, logs, rule_a = {}, {}, {}
    if (out_dir / 'status.txt').exists():
        for ln in (out_dir / 'status.txt').read_text().splitlines():
            f = ln.split()
            if len(f) >= 2 and f[0].startswith('i115_'):
                status[f[0]] = int(f[1]) if f[1].lstrip('-').isdigit() else 99   # the last line of a tag wins
    for t in status:
        p = out_dir / 'logs' / (t + '.log')
        if p.exists():
            logs[t] = parse_log(p.read_text(errors='replace'))
    p = out_dir / 'rulea_Car.txt'
    if p.exists():
        rule_a = parse_rule_a(p.read_text(errors='replace'))
    return status, logs, rule_a


def row_values(r, status, logs, rule_a):
    """(values, problems) of one row of R.ROWS."""
    target, row, seed, job, epoch, cfg, _, stats = r
    t = R.tag(target, row, seed, job, stats)
    if t not in status:
        return None, ['%s: not run' % t]
    bad = [] if status[t] == 0 else ['%s: exit %d' % (t, status[t])]
    lg = logs.get(t)
    if lg is None:
        return None, bad + ['%s: no log' % t]
    if lg['loaded'] is None or lg['loaded'][0] != lg['loaded'][1] or lg['not_updated']:
        bad.append('%s: checkpoint not fully loaded (%s, %d not updated)' % (t, lg['loaded'], lg['not_updated']))
    if stats == 'target' and (lg['stats'] is None or lg['stats'][0] != STATS_FRAMES or lg['stats'][2] != 'train'):
        bad.append('%s: AdaBN statistics %s, not %d TRAIN frames' % (t, lg['stats'], STATS_FRAMES))
    if stats == 'none' and lg['stats'] is not None:
        bad.append('%s: a `none` row logged AdaBN statistics %s' % (t, lg['stats']))
    if target == 'kitti' and not lg['fov_filter']:
        bad.append('%s: no DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: True in the log' % t)
    if target in R.RULE_A:
        ra = rule_a.get(t)
        if not ra:
            return None, bad + ['%s: rule A not scored' % t]
        vals = {'car': ra['car'], 'car05': ra.get('car05')}
    else:
        if 'car' not in lg:
            return None, bad + ['%s: no Car block in the log' % t]
        vals = {'car': lg['car'], 'car05': lg.get('car05')}
        if target == 'kitti' and len(set(lg['car_cols'])) == 1:
            bad.append('%s: three equal difficulty columns on a KITTI target' % t)
    vals['wandb'] = lg['wandb']
    if stats == 'none' and row == 'O' and seed == 666:
        want = R.RECORDED_O666[target][0]
        if abs(vals['car'][0] - want) > R.TOL:
            bad.append('%s: procedure check %.4f against %.4f on record' % (t, vals['car'][0], want))
    return vals, bad


def read_target(target, vals, problems):
    """Every term of one target whose rows exist in the plan; vals[(row, seed, stats)] -> values."""
    out = {'name': R.NAME[target], 'terms': {}, 'problems': list(problems.get(('pc',), []))}
    pc = ('O', 666, 'none')
    if pc not in vals or problems.get(pc):
        out['read'] = False
        out['problems'] += problems.get(pc, ['procedure check not scored'])
        return out
    out['read'] = True
    rows_here = {r for (t, r) in R.JOBS if t == target}
    oa = [vals.get(('O', s, 'target')) for s in R.SEEDS]
    if all(oa) and not any(problems.get(('O', s, 'target')) for s in R.SEEDS):
        ch = [v['car'][0] - o[0] for v, o in zip(oa, ORACLE[target])]
        out['oracle_change'] = dict(per_seed=ch, flag=[abs(x) > ORACLE_FLAG for x in ch])
    for name, a, b in TERMS:
        if a not in rows_here or b not in rows_here:
            continue
        keys = [(x, s, 'target') for s in R.SEEDS for x in (a, b)]
        bad = [p for k in keys for p in problems.get(k, [])] + ['%s seed %d not scored' % (k[0], k[1]) for k in keys
                                                                if k not in vals]
        res = {'rows': (a, b), 'as_trained': AS_TRAINED[target].get(name),
               'read_as_trained': (target, name) in READ_AS_TRAINED}
        if bad:
            res.update(word='not read', problems=bad)
            out['terms'][name] = res
            continue
        ta = [vals[(a, s, 'target')]['car'][0] - vals[(b, s, 'target')]['car'][0] for s in R.SEEDS]
        t3 = [vals[(a, s, 'target')]['car'][1] - vals[(b, s, 'target')]['car'][1] for s in R.SEEDS]
        res.update(term_ada=ta, mean_ada=mean(ta), spread_ada=max(ta) - min(ta), word=word_term(ta),
                   term_ada_3d=t3, mean_ada_3d=mean(t3))
        c05 = [(vals[(a, s, 'target')]['car05'], vals[(b, s, 'target')]['car05']) for s in R.SEEDS]
        if all(x and y for x, y in c05):
            res['term_ada_iou05'] = [x[0] - y[0] for x, y in c05]
        if res['read_as_trained']:
            m_t = res['as_trained']
            r = mean(ta) / m_t
            _, _, w = share_word(ta, [m_t] * len(ta))
            res.update(r=r, removed=1 - r, share_word=w.replace(', seeds disagree', ''))
        elif res['word'] != 'not detected':
            res['share_word'] = 'appears under AdaBN (Table S1 does not read it as trained)'
        else:
            res['share_word'] = 'not formed: Table S1 does not read the term as trained'
        out['terms'][name] = res
    return out


def readings(status, logs, rule_a):
    per_target_vals, per_target_problems = {t: {} for t in R.TARGETS}, {t: {} for t in R.TARGETS}
    for r in R.ROWS:
        target, row, seed, _, _, _, _, stats = r
        v, bad = row_values(r, status, logs, rule_a)
        if v is not None:
            per_target_vals[target][(row, seed, stats)] = v
        if bad:
            per_target_problems[target][(row, seed, stats)] = bad
    return {t: read_target(t, per_target_vals[t], per_target_problems[t]) for t in R.TARGETS}


def fmt(x, nd=2):
    return 'NA' if x is None else ('%+.*f' % (nd, x))


def report(res):
    out = ['item 115: Table S1 factor swaps under full AdaBN (target TRAIN statistics), Car BEV AP_R40 at 0.7, seeds 666 / 667']
    for t in R.TARGETS:
        r = res[t]
        out.append('\n== %s' % r['name'])
        if not r['read']:
            out.append('  NOT READ: ' + '; '.join(r['problems']))
            continue
        oc = r.get('oracle_change')
        if oc:
            out.append('  oracle under AdaBN minus as trained: %s / %s%s' % (
                fmt(oc['per_seed'][0]), fmt(oc['per_seed'][1]), '  FLAG (> 1 AP)' if any(oc['flag']) else ''))
        for name, x in r['terms'].items():
            if x['word'] == 'not read':
                out.append('  %-22s NOT READ: %s' % (name, '; '.join(x['problems'][:3])))
                continue
            out.append('  %-22s as trained %s | AdaBN %s / %s (mean %s, 3D %s) | %s | %s%s' % (
                name, fmt(x['as_trained']), fmt(x['term_ada'][0]), fmt(x['term_ada'][1]), fmt(x['mean_ada']),
                fmt(x['mean_ada_3d']), x['word'], x['share_word'],
                ('; removed %.0f %%' % (100 * x['removed'])) if 'removed' in x else ''))
    return '\n'.join(out)


def not_read(res, status):
    """Targets or terms with rows on disk that are not read."""
    ran = {k.split('_')[1] for k in status}
    bad = [t for t in R.TARGETS if t in ran and not res[t]['read']]
    bad += ['%s %s' % (t, n) for t in R.TARGETS if res[t]['read'] for n, x in res[t]['terms'].items()
            if x['word'] == 'not read']
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='/home/koyama/data/item115')
    p.add_argument('--json')
    args = p.parse_args(argv)
    status, logs, rule_a = load(args.out)
    res = readings(status, logs, rule_a)
    print(report(res))
    bad = not_read(res, status)
    if bad:
        print('\nnot read: ' + ', '.join(bad))
    Path(args.json or Path(args.out) / 'item115_readings.json').write_text(json.dumps(res, indent=1, default=str))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
