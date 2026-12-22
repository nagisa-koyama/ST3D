"""Item 147's reader (experiments_md 20261003_05 §5 item 147; rows in analysis/item147_rows.py). Standard library only.
Readings fixed in T05 before any score.

    python3 analysis/item147_read.py [--out /home/koyama/data/item147] [--scored K L64 ...]   # default: plan(kept)

Reads $OUT/direction/item137_direction.json (R1), $OUT/status.txt ("tag exit ckpt"), each row's $OUT/logs/<tag>.log (item
113's parser), $OUT/rulea_Car_*.txt (rule A for PandaSet-64, item 113's parser), and the reader JSONs of items 135 / 136 / 146
for the four pairs already scored by the same procedure. Writes $OUT/read_item147.{json,txt}.

R1, per pair: item 137's class ("denser" when one source frame reaches the target in all 13 bins of 5 m, 5-70 m). NOT READ
unless the procedure check and the validation pass and the four pairs already read (items 137 / 146) reproduce their class and
N = 1 ratios within 0.001. A target is KEPT when it has at least one sparser and one denser source.
R2, per pair (main detector = the one-GPU detector of the source where it exists) and seed: a = as trained, b = full AdaBN,
d = b - a, loss = oracle - a (oracle of the target paired by seed). The words, in this order (the paper session's rule; the
spread test before "does not gain", as item 135's):
  gains           d >= 2 at both seeds
  hurts           d <= -2 at both seeds
  sign only (+/-) the seeds' d more than 3 apart
  does not gain   |mean d| < 2
  n.d.            anything else
R3, per kept target (main detectors): "follows the direction" when every sparser pair gains and no denser pair gains (each
denser pair does not gain or hurts); "against the direction" when every denser pair gains and no sparser pair gains; else "no
direction split". Loss-matched contrasts: each (sparser, denser) pair of a target whose mean losses lie within 5 AP:
"direction" when the sparser gains and the denser does not gain or hurts, "against" in reverse, else "same word / undecided".
Beside, deciding nothing: counts over all kept targets, Spearman rho of mean loss against mean d (all pairs, and per class).
R4, layout: on every target with both Waymo detectors, the words of W1 (1 GPU) and W2 (2 GPUs, per-GPU BN), mean d of each,
and whether the word changes (likewise P1 against P2 once P1 exists).
Gates, or the rows they cover are not read: each procedure check within 0.05 of its record; every row exit 0, checkpoint fully
loaded, `target` rows 1,000 TRAIN frames, `none` rows no statistics, no normalization layer replaced, KITTI rows with the FOV
filter and three distinct difficulty columns, other targets with three equal columns, PandaSet-64 rows scored under rule A.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item113_read as R13r  # noqa: E402
import item147_rows as R  # noqa: E402

RULE, SPREAD, MATCH, STATS_FRAMES = 2.0, 3.0, 5.0, 1000


def mean(v):
    return sum(v) / len(v)


def word(d):
    if d is None or any(x is None for x in d):
        return 'not read'
    m = mean(d)
    if all(x >= RULE for x in d):
        return 'gains'
    if all(x <= -RULE for x in d):
        return 'hurts'
    if abs(d[0] - d[1]) > SPREAD:
        return 'sign only (%s)' % ('+' if m > 0 else '-')
    if abs(m) < RULE:
        return 'does not gain'
    return 'n.d.'


def direction_reading(sp, de):
    """sp / de: words of the sparser / denser main pairs of one target."""
    if not sp or not de or any(w == 'not read' for w in sp + de):
        return 'not read'
    no = ('does not gain', 'hurts')
    if all(w == 'gains' for w in sp) and all(w in no for w in de):
        return 'follows the direction'
    if all(w == 'gains' for w in de) and all(w in no for w in sp):
        return 'against the direction'
    return 'no direction split'


def contrast(ws, wd):
    no = ('does not gain', 'hurts')
    if ws == 'gains' and wd in no:
        return 'direction'
    if wd == 'gains' and ws in no:
        return 'against'
    return 'same word / undecided'


def spearman(x, y):
    if len(x) < 3:
        return None

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return None if den == 0 else num / den


# ----------------------------------------------------------------------------------------------------------------
def load(out):
    status = {}
    if (out / 'status.txt').exists():
        for ln in (out / 'status.txt').read_text().splitlines():
            f = ln.split()
            if len(f) >= 2 and f[0].startswith('i147'):
                status[f[0]] = int(f[1]) if f[1].lstrip('-').isdigit() else 99     # the last line of a tag wins
    logs = {t: R13r.parse_log((out / 'logs' / (t + '.log')).read_text(errors='replace'))
            for t in status if (out / 'logs' / (t + '.log')).exists()}
    rule_a = {}
    for p in sorted(out.glob('rulea_Car_*.txt'), key=lambda q: q.stat().st_mtime):
        for t, v in R13r.parse_rule_a(p.read_text(errors='replace'), 'Car', prefix='i147').items():
            rule_a.setdefault(t, {}).update(v)
    return status, logs, rule_a


def value(tag, cfg, stats, kitti, rule_a_row, status, logs, rule_a):
    """((bev, 3d), wandb, problems) of one scored row."""
    if status.get(tag) != 0:
        return None, None, ['%s: exit %s' % (tag, status.get(tag))]
    lg = logs.get(tag)
    if lg is None:
        return None, None, ['%s: no log' % tag]
    bad = []
    if lg['loaded'] is None or lg['loaded'][0] != lg['loaded'][1] or lg['not_updated']:
        bad.append('%s: checkpoint not fully loaded (%s, %d not updated)' % (tag, lg['loaded'], lg['not_updated']))
    if stats == 'target' and (lg['stats'] is None or lg['stats'][0] != STATS_FRAMES or lg['stats'][2] != 'train'):
        bad.append('%s: AdaBN statistics %s, not %d TRAIN frames' % (tag, lg['stats'], STATS_FRAMES))
    if stats == 'none' and lg['stats'] is not None:
        bad.append('%s: statistics logged on an as-trained row' % tag)
    if lg['swapped'] is not None:
        bad.append('%s: %s normalization layers replaced' % (tag, lg['swapped']))
    if rule_a_row:
        v = rule_a.get(tag, {}).get('car')
        if v is None:
            return None, lg['wandb'], bad + ['%s: rule A not scored' % tag]
    else:
        if 'car' not in lg:
            return None, lg['wandb'], bad + ['%s: no Car block' % tag]
        v = lg['car']
        cols = lg['car_cols']
        if kitti and (not lg['fov_filter'] or len(set(cols)) == 1):
            bad.append('%s: KITTI row without the FOV filter or with three equal columns' % tag)
        if not kitti and len(set(cols)) != 1:
            bad.append('%s: three different columns on a non-KITTI target' % tag)
    return v, lg['wandb'], bad


def reused(src, tgt, seed, job, stats):
    path, pat, _ = R.REUSED[(src, tgt)]
    rows = json.load(open(path))['rows']
    r = rows.get(pat % (stats, seed, job))
    if r is None or r.get('bev07') is None:
        return None, None, ['%s: not in %s' % (pat % (stats, seed, job), path)]
    return (r['bev07'], r.get('d307')), r.get('wandb'), []


def r1(out):
    p = out / 'direction' / 'item137_direction.json'
    if not p.exists():
        return dict(read=False, why='no direction output', classes={})
    res = json.load(open(p))
    ok = all(v.get('passed', False) for v in res['procedure_check'].values()) and res['validation'].get('passed', False)
    rep = {}
    for name, (path, key) in R.RECORDED_R1.items():
        mine, rec = res['pairs'].get(name), json.load(open(path))['pairs'][key]
        rep[name] = bool(mine and mine['cls'] == rec['cls'] and len(mine['rows'][0]['ratio']) == 13 and
                         all(abs(a - b) <= 0.001 for a, b in zip(mine['rows'][0]['ratio'], rec['rows'][0]['ratio'])))
    if not all(rep.values()):
        ok = False
    classes, rows = {}, {}
    for d, t in R.direction_pairs():
        c = res['pairs'].get(R.direction_name(d, t))
        if c is None:
            continue
        classes[(d, t)] = c['cls']
        r = c['rows'][0]
        rows[R.direction_name(d, t)] = dict(cls=c['cls'], bins_ok=r['bins_ok'], min_ratio=r['min_ratio'], ratio=r['ratio'])
    return dict(read=ok and len(classes) == 16,
                why='' if ok else 'procedure check, validation or a recorded pair failed (%s)' % rep,
                classes=classes, rows=rows, procedure_check=res['procedure_check'], validation=res['validation'],
                recorded_reproduced=rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(R.OUT))
    ap.add_argument('--scored', nargs='*', default=None, help='targets to read (default: every target of plan(kept))')
    a = ap.parse_args()
    out = Path(a.out)
    D = r1(out)
    kept = R.kept_targets(D['classes']) if D['read'] else []
    pl = R.plan(kept)
    scored = a.scored if a.scored is not None else [t for t in R.TGT if t in pl]
    status, logs, rule_a = load(out)
    res = dict(R1={k: v for k, v in D.items() if k != 'classes'}, kept=kept, scored=scored, checks=[], pairs={}, problems=[])
    # procedure checks
    for tag, cfg, job, epoch, stats in R.checks(scored):
        rec = R.CHECKS[tag]
        v, wb, bad = value(tag, cfg, stats, 'nuscenes2kitti' in cfg, rec[5], status, logs, rule_a)
        passed = v is not None and not bad and abs(v[0] - rec[4]) <= R.TOL
        res['checks'].append(dict(tag=tag, value=None if v is None else v[0], record=rec[4], passed=passed, wandb=wb,
                                  what=rec[6], problems=bad))
    checks_ok = all(c['passed'] for c in res['checks'])
    # pairs
    for t in scored:
        for s in pl.get(t, []):
            if not R.SRC[s]['jobs']:
                continue
            key = '%s->%s' % (s, t)
            a_, b_, w_, bad = [], [], {}, []
            for i, seed in enumerate(R.SEEDS):
                job = R.SRC[s]['jobs'][i]
                for st, acc in (('none', a_), ('target', b_)):
                    if (s, t) in R.REUSED:
                        v, wb, pb = reused(s, t, seed, job, st)
                    else:
                        v, wb, pb = value(R.tag(s, t, st, seed, job), R.twin_path(s, t), st, t == 'K', R.TGT[t]['rule_a'],
                                          status, logs, rule_a)
                    acc.append(v)
                    w_['%d %s' % (seed, st)] = wb
                    bad += pb
            ok = not bad and checks_ok
            bev_a = [None if v is None else v[0] for v in a_]
            bev_b = [None if v is None else v[0] for v in b_]
            d = [None if x is None or y is None else y - x for x, y in zip(bev_a, bev_b)]
            loss = [None if x is None else o - x for o, x in zip(R.TGT[t]['oracle'], bev_a)]
            dataset = R.SRC[s]['dataset']
            res['pairs'][key] = dict(
                source=s, target=t, layout=R.SRC[s]['layout'], main=(s == R.main_source(dataset)),
                reused=(s, t) in R.REUSED, direction=D['classes'].get((dataset, t)) if D['read'] else None,
                as_trained=bev_a, adabn=bev_b, d=d, loss=loss, oracle=list(R.TGT[t]['oracle']),
                as_trained_3d=[None if v is None else v[1] for v in a_], adabn_3d=[None if v is None else v[1] for v in b_],
                word=word(d) if ok else 'not read', wandb=w_, problems=bad)
            res['problems'] += bad
    # R3, per kept target
    res['R3'] = {}
    pooled = []
    for t in kept:
        main = [p for p in res['pairs'].values() if p['target'] == t and p['main']]
        sp = [p for p in main if p['direction'] == 'sparser']
        de = [p for p in main if p['direction'] == 'denser']
        con = []
        for x in sp:
            for y in de:
                if None in x['loss'] or None in y['loss']:
                    continue
                if abs(mean(x['loss']) - mean(y['loss'])) <= MATCH:
                    con.append(dict(sparser=x['source'], denser=y['source'], loss=(mean(x['loss']), mean(y['loss'])),
                                    words=(x['word'], y['word']), reading=contrast(x['word'], y['word'])))
        res['R3'][t] = dict(sparser={p['source']: p['word'] for p in sp}, denser={p['source']: p['word'] for p in de},
                            reading=direction_reading([p['word'] for p in sp], [p['word'] for p in de]), contrasts=con)
        pooled += [p for p in main if None not in p['d'] and None not in p['loss'] and p['word'] != 'not read']
    res['R3_beside'] = dict(
        sparser_gains='%d / %d' % (sum(p['word'] == 'gains' for p in pooled if p['direction'] == 'sparser'),
                                   sum(p['direction'] == 'sparser' for p in pooled)),
        denser_gains='%d / %d' % (sum(p['word'] == 'gains' for p in pooled if p['direction'] == 'denser'),
                                  sum(p['direction'] == 'denser' for p in pooled)),
        rho_all=spearman([mean(p['loss']) for p in pooled], [mean(p['d']) for p in pooled]),
        rho_sparser=spearman([mean(p['loss']) for p in pooled if p['direction'] == 'sparser'],
                             [mean(p['d']) for p in pooled if p['direction'] == 'sparser']),
        rho_denser=spearman([mean(p['loss']) for p in pooled if p['direction'] == 'denser'],
                            [mean(p['d']) for p in pooled if p['direction'] == 'denser']))
    # R4, layout
    res['R4'] = {}
    for one, two in (('W1', 'W2'), ('P1', 'P2')):
        for t in scored:
            p1, p2 = res['pairs'].get('%s->%s' % (one, t)), res['pairs'].get('%s->%s' % (two, t))
            if p1 and p2:
                m1 = None if None in p1['d'] else mean(p1['d'])
                m2 = None if None in p2['d'] else mean(p2['d'])
                res['R4']['%s/%s on %s' % (one, two, t)] = dict(
                    words=(p1['word'], p2['word']), mean_d=(m1, m2), word_changes=p1['word'] != p2['word'],
                    as_trained=(p1['as_trained'], p2['as_trained']))
    json.dump(res, open(out / 'read_item147.json', 'w'), indent=1, default=str)
    report(res, out)
    return 0 if checks_ok and not res['problems'] and D['read'] else 1


def report(res, out):
    f = lambda v: '--' if v is None else '%.2f' % v  # noqa: E731
    L = ['item 147: same-target pairs of opposite direction, Car BEV AP_R40 IoU 0.7 (PandaSet-64 rule A)', '',
         'R1 (%s):' % ('read' if res['R1']['read'] else 'NOT READ: ' + res['R1']['why'])]
    for k, v in res['R1'].get('rows', {}).items():
        L.append('  %-10s %-8s N=1 bins >= 1: %2d / 13, min %.2f  %s' % (k, v['cls'], v['bins_ok'], v['min_ratio'],
                                                                          ' '.join('%.2f' % x for x in v['ratio'])))
    L += ['  kept targets: %s; scored: %s' % (res['kept'], res['scored']), '', 'checks:']
    L += ['  %-40s %s (record %.4f) %s %s' % (c['tag'], f(c['value']), c['record'], 'pass' if c['passed'] else 'FAIL',
                                             '; '.join(c['problems'])) for c in res['checks']]
    L += ['', 'R2 (pair: layout, direction, as trained, AdaBN, d per seed, mean loss, word):']
    for k, p in res['pairs'].items():
        L.append('  %-9s %-23s %-8s %s / %s -> %s / %s, d %s / %s, loss %s, %s%s%s' % (
            k, p['layout'], p['direction'], f(p['as_trained'][0]), f(p['as_trained'][1]), f(p['adabn'][0]),
            f(p['adabn'][1]), f(p['d'][0]), f(p['d'][1]), f(None if None in p['loss'] else mean(p['loss'])), p['word'],
            '' if p['main'] else ' (beside)', ' (reused)' if p['reused'] else ''))
    L += ['', 'R3 (main detectors):']
    for t, r in res['R3'].items():
        L.append('  %s: %s; sparser %s, denser %s' % (t, r['reading'], r['sparser'], r['denser']))
        for c in r['contrasts']:
            L.append('    loss-matched %s (%.1f) vs %s (%.1f): %s / %s -> %s' % (
                c['sparser'], c['loss'][0], c['denser'], c['loss'][1], c['words'][0], c['words'][1], c['reading']))
    b = res['R3_beside']
    L.append('  beside: sparser pairs that gain %s, denser %s; Spearman(loss, d) all %s, sparser %s, denser %s' % (
        b['sparser_gains'], b['denser_gains'], f(b['rho_all']), f(b['rho_sparser']), f(b['rho_denser'])))
    L += ['', 'R4 (layout):']
    for k, r in res['R4'].items():
        L.append('  %s: words %s / %s, mean d %s / %s, word changes: %s' % (
            k, r['words'][0], r['words'][1], f(r['mean_d'][0]), f(r['mean_d'][1]), r['word_changes']))
    if res['problems']:
        L += ['', 'problems:'] + ['  ' + x for x in res['problems']]
    (out / 'read_item147.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    sys.exit(main())
