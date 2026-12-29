"""Item 122's reader (experiments_md 20261003_05 §5 item 122; rows in analysis/item122_rows.py). Standard library only.

    python3 analysis/item122_read.py --out /home/koyama/data/item122 [--item113 /home/koyama/data/item113/item113_readings.json]

Reads $OUT/status.txt ("tag exit ckpt"), each row's $OUT/logs/<tag>.log (item 113's parser) and the rule-A files
$OUT/rulea_{Car,Pedestrian}_*.txt, checks every row, then gives the readings fixed in T05 before any number. A target is read
only if its six rows pass and both KITTI procedure checks reproduce the record within 0.05. Exit 1 if any target is not read.

Per target t and seed s (Car BEV AP_R40 at IoU 0.7; PandaSet under rule A, PandarGT in the cone):
  e_s = LN_s - BNada_s, LN from item 113 part N (37409 / 37411 / 37413, paired by seed with 32373 / 32411 / 32434).
  Word by the manuscript's 2-AP rule at three seeds: |mean| >= 2 with one sign at every seed -> LN above (below) BN + AdaBN;
  seeds more than 3 AP apart -> sign only; otherwise within the resolution.
  Beside: d_s = BNada_s - BN_s (AdaBN against as trained), and the layout difference, the one-GPU means minus the two-GPU
  means of item 113 parts C + S (25743 / 31818 / 32207), as trained and under AdaBN.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item113_read as R13r  # noqa: E402
import item122_rows as R  # noqa: E402

RULE, SPREAD, STATS_FRAMES = 2.0, 3.0, 1000
SEEDS = sorted(R.BN1_JOBS)
# The one-layout rows already on record (supplement Table tab:lnstack, one-GPU BN references; LN item 68), three-seed means.
RECORDS_ONE_LAYOUT = {'kitti': {'bn': 38.15, 'bn_ada': 65.82, 'ln': 70.75}, 'waymo': {'bn': 1.50, 'bn_ada': 41.90, 'ln': 43.66}}


def mean(v):
    return sum(v) / len(v)


def load(out_dir):
    out_dir = Path(out_dir)
    status = {}
    if (out_dir / 'status.txt').exists():
        for ln in (out_dir / 'status.txt').read_text().splitlines():
            f = ln.split()
            if len(f) >= 2 and f[0].startswith('i122_'):
                status[f[0]] = int(f[1]) if f[1].lstrip('-').isdigit() else 99   # the last line of a tag wins
    logs = {}
    for t in status:
        p = out_dir / 'logs' / (t + '.log')
        if p.exists():
            logs[t] = R13r.parse_log(p.read_text(errors='replace'))
    rule_a = {}
    for cls in ('Car', 'Pedestrian'):
        for p in sorted(out_dir.glob('rulea_%s_*.txt' % cls), key=lambda q: q.stat().st_mtime):
            for t, v in R13r.parse_rule_a(p.read_text(errors='replace'), cls, prefix='i122_').items():
                rule_a.setdefault(t, {}).update(v)
    return status, logs, rule_a


def row_values(r, status, logs, rule_a):
    """(values, problems) of one row of R.ROWS."""
    part, row, seed, job, epoch, cfg, _, stats = r
    t = R.tag(part, row, seed, job, stats)
    if status.get(t) != 0:
        return None, ['%s: exit %s' % (t, status.get(t))]
    lg = logs.get(t)
    if lg is None:
        return None, ['%s: no log' % t]
    bad = []
    if lg['loaded'] is None or lg['loaded'][0] != lg['loaded'][1] or lg['not_updated']:
        bad.append('%s: checkpoint not fully loaded (%s, %d not updated)' % (t, lg['loaded'], lg['not_updated']))
    if stats == 'target' and (lg['stats'] is None or lg['stats'][0] != STATS_FRAMES or lg['stats'][2] != 'train'):
        bad.append('%s: AdaBN statistics %s, not %d TRAIN frames' % (t, lg['stats'], STATS_FRAMES))
    if lg['swapped'] is not None:
        bad.append('%s: %s normalization layers replaced in a BN detector' % (t, lg['swapped']))
    if part == 'K' and not lg['fov_filter']:
        bad.append('%s: no DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER: True in the log' % t)
    if R.pandaset_target(part, row) is not None:
        ra = rule_a.get(t, {})
        if 'car' not in ra or 'ped' not in ra:
            return None, bad + ['%s: rule A not scored (%s)' % (t, sorted(ra))]
        vals = dict(ra)
        vals.setdefault('car05', None)
    else:
        if 'car' not in lg or 'ped' not in lg:
            return None, bad + ['%s: no Car / Pedestrian block in the log' % t]
        vals = {'car': lg['car'], 'car05': lg.get('car05'), 'ped': lg['ped']}
        if part == 'K' and len(set(lg['car_cols'])) == 1:
            bad.append('%s: three equal difficulty columns on a KITTI target' % t)
    vals['wandb'] = lg['wandb']
    key = (part, row, seed, stats)
    if key in R.RECORDED:
        want = R.RECORDED[key][0]
        if abs(vals['car'][0] - want) > R.TOL:
            bad.append('%s: procedure check %.4f against %.4f on record (%s)' % (t, vals['car'][0], want, R.RECORDED[key][2]))
    return vals, bad


def word_e(es):
    m = mean(es)
    one = all(x > 0 for x in es) or all(x < 0 for x in es)
    if abs(m) >= RULE and one:
        w = 'LN above BN + AdaBN' if m > 0 else 'LN below BN + AdaBN'
        return w + (', sign only (seeds %.2f apart)' % (max(es) - min(es)) if max(es) - min(es) > SPREAD else '')
    return 'within the resolution (|mean| < 2 or mixed signs)'


def read_target(t, vals, item113):
    bn = [vals[('B', 'bn1_' + t, s, 'none')]['car'] for s in SEEDS]
    ada = [vals[('B', 'bn1_' + t, s, 'target')]['car'] for s in SEEDS]
    ln = [tuple(x) for x in item113['N_' + t]['car']]
    e = [a[0] - b[0] for a, b in zip(ln, ada)]
    d = [a[0] - b[0] for a, b in zip(ada, bn)]
    c = item113['C'][t]
    two_none = [c['none'][str(s)][0] for s in SEEDS]
    two_ada = [c['ada'][str(s)][0] for s in SEEDS]
    return dict(
        seeds=SEEDS, bn=bn, bn_ada=ada, ln=ln,
        mean_bn=mean([x[0] for x in bn]), mean_bn_ada=mean([x[0] for x in ada]), mean_ln=mean([x[0] for x in ln]),
        mean_bn_3d=mean([x[1] for x in bn]), mean_bn_ada_3d=mean([x[1] for x in ada]), mean_ln_3d=mean([x[1] for x in ln]),
        e=e, mean_e=mean(e), spread_e=max(e) - min(e), word=word_e(e),
        e_3d=[a[1] - b[1] for a, b in zip(ln, ada)],
        d_ada=d, mean_d_ada=mean(d),
        two_gpu_none=two_none, two_gpu_ada=two_ada,
        layout_none=mean([x[0] for x in bn]) - mean(two_none), layout_ada=mean([x[0] for x in ada]) - mean(two_ada),
        ped_bn_ada=[vals[('B', 'bn1_' + t, s, 'target')]['ped'] for s in SEEDS],
        ped_ln=[tuple(x) for x in item113['N_' + t]['ped']],
        wandb={s: (vals[('B', 'bn1_' + t, s, 'none')]['wandb'], vals[('B', 'bn1_' + t, s, 'target')]['wandb'])
               for s in SEEDS})


def readings(out_dir, item113_path):
    status, logs, rule_a = load(out_dir)
    vals, problems = {}, {}
    for r in R.ROWS:
        v, bad = row_values(r, status, logs, rule_a)
        key = (r[0], r[1], r[2], r[7])
        if v is not None:
            vals[key] = v
        if bad:
            problems[R.tag(r[0], r[1], r[2], r[3], r[7])] = bad
    k_ok = all(('K', 'bn1_kitti', 666, st) in vals and R.tag('K', 'bn1_kitti', 666, R.BN1_JOBS[666], st) not in problems
               for st in ('none', 'target'))
    item113 = json.loads(Path(item113_path).read_text())['units']
    units, not_read = {}, {}
    for t in R.TARGETS:
        keys = [('B', 'bn1_' + t, s, st) for s in SEEDS for st in ('none', 'target')]
        missing = [R.tag(k[0], k[1], k[2], R.BN1_JOBS[k[2]], k[3]) for k in keys
                   if k not in vals or R.tag(k[0], k[1], k[2], R.BN1_JOBS[k[2]], k[3]) in problems]
        if not k_ok:
            not_read[t] = 'KITTI procedure check not passed'
        elif missing:
            not_read[t] = 'rows not passed: %s' % missing
        else:
            units[t] = read_target(t, vals, item113)
    if k_ok:
        units['procedure_check'] = {st: vals[('K', 'bn1_kitti', 666, st)]['car'] for st in ('none', 'target')}
    return dict(units=units, not_read=not_read, problems=problems, records_one_layout=RECORDS_ONE_LAYOUT)


def report(res):
    lines = ['item 122: one-GPU BN source-only detectors (32373 / 32411 / 32434) on the four other swap targets']
    if 'procedure_check' in res['units']:
        pc = res['units']['procedure_check']
        lines.append('procedure check, 32373 on KITTI: as trained %.4f (record 35.4755), AdaBN %.4f (record 63.0041)'
                     % (pc['none'][0], pc['target'][0]))
    for t in R.TARGETS:
        u = res['units'].get(t)
        if u is None:
            lines.append('%s: NOT READ (%s)' % (t, res['not_read'].get(t)))
            continue
        lines.append('%s (%s): BN %.2f, BN + AdaBN %.2f, LN %.2f (3D %.2f / %.2f / %.2f)' % (
            t, R.TARGET_NAME[t], u['mean_bn'], u['mean_bn_ada'], u['mean_ln'], u['mean_bn_3d'], u['mean_bn_ada_3d'],
            u['mean_ln_3d']))
        lines.append('   e = LN - BN+AdaBN per seed %s, mean %+.2f, spread %.2f: %s' % (
            ' / '.join('%+.2f' % x for x in u['e']), u['mean_e'], u['spread_e'], u['word']))
        lines.append('   d = AdaBN - as trained per seed %s, mean %+.2f' % (' / '.join('%+.2f' % x for x in u['d_ada']),
                                                                          u['mean_d_ada']))
        lines.append('   layout (one GPU - two GPUs, means): as trained %+.2f, AdaBN %+.2f' % (u['layout_none'],
                                                                                            u['layout_ada']))
    for t, v in res['records_one_layout'].items():
        lines.append('%s (on record, one GPU): BN %.2f, BN + AdaBN %.2f, LN %.2f' % (t, v['bn'], v['bn_ada'], v['ln']))
    for t, bad in sorted(res['problems'].items()):
        lines.append('PROBLEM %s: %s' % (t, '; '.join(bad)))
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='/home/koyama/data/item122')
    p.add_argument('--item113', default='/home/koyama/data/item113/item113_readings.json')
    p.add_argument('--json', default=None)
    a = p.parse_args()
    res = readings(a.out, a.item113)
    print(report(res))
    Path(a.json or (Path(a.out) / 'item122_readings.json')).write_text(json.dumps(res, indent=1, default=str))
    sys.exit(1 if res['not_read'] else 0)


if __name__ == '__main__':
    main()
