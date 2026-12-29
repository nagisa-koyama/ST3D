"""Reader of item 148 (experiments_md 20261003_05 §5 item 148, design fixed 2026-12-22 22:47 JST, before any job): the
P_s->N lattice term at three seeds (part A) and against the 2.0-deg lattice S2 (part B). Standard library only.

Car BEV AP_R40 at IoU 0.7. nuScenes rows from their adabn_eval logs; PandaSet-64 rows under rule A. Seeds 666 / 667 of P
and L are the records in item148_rows.RECORDS, which the procedure checks (seed 666 rescored) must reproduce within 0.05.
Words, the paper's rule: a difference is interpreted when its mean over seeds is at least 2 AP and its sign is the same at
every seed; with a per-seed spread over 3 AP only its sign is quoted.

    python analysis/item148_read.py --out /home/koyama/data/item148
writes read_item148.{json,txt}; exit 1 if a check fails or a problem is found (the values are still written).
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import item113_read as R13r  # noqa: E402
import item148_rows as R  # noqa: E402

RULE = 2.0
SPREAD = 3.0
STATS_FRAMES = 1000
SEEDS = (666, 667, 668)
TRAIN_LOGS = '/home/koyama/code/ST3D/tools/logs'
CAL_JSON = '/home/koyama/data/item148/cal/calibration.json'


def mean(v):
    return sum(v) / len(v)


def word(ds):
    """The paper's rule on per-seed differences: '+' / '-' (interpreted), '+ (sign only)' / '- (sign only)' when the
    per-seed spread exceeds 3 AP, else 'not interpreted'."""
    if not ds or any(d is None for d in ds):
        return 'missing'
    m = mean(ds)
    same = all(d > 0 for d in ds) or all(d < 0 for d in ds)
    if abs(m) < RULE or not same:
        return 'not interpreted'
    s = '+' if m > 0 else '-'
    return s + ' (sign only)' if max(ds) - min(ds) > SPREAD else s


def joint(a, b):
    """Part B's joint word from (a) P - S2 and (b) S2 - L."""
    ia, ib = a.split()[0] if a[0] in '+-' else None, b.split()[0] if b[0] in '+-' else None
    if ia == '-':
        return 'the coarser lattice is better'
    if ia == '+' and ib == '+':
        return 'both'
    if ia == '+':
        return "nuScenes' spacing"
    if ib == '+':
        return 'line structure'
    return 'n.d.'


def load(out):
    status = {}
    if (out / 'status.txt').exists():
        for ln in (out / 'status.txt').read_text().splitlines():
            f = ln.split()
            if len(f) >= 2 and R.parse_tag(f[0]):
                status[f[0]] = int(f[1]) if f[1].lstrip('-').isdigit() else 99     # the last line of a tag wins
    logs = {t: R13r.parse_log((out / 'logs' / (t + '.log')).read_text(errors='replace'))
            for t in status if (out / 'logs' / (t + '.log')).exists()}
    rule_a = {}
    for p in sorted(out.glob('rulea_Car_*.txt'), key=lambda q: q.stat().st_mtime):
        for t, v in R13r.parse_rule_a(p.read_text(errors='replace'), 'Car', prefix='i148').items():
            rule_a.setdefault(t, {}).update(v)
    return status, logs, rule_a


def value(t, status, logs, rule_a):
    """((bev, 3d), wandb, problems) of one scored row."""
    if status.get(t) != 0:
        return None, None, ['%s: exit %s' % (t, status.get(t))]
    lg = logs.get(t)
    if lg is None:
        return None, None, ['%s: no log' % t]
    _, _, tgt, stats, _, _ = R.parse_tag(t)
    bad = []
    if lg['loaded'] is None or lg['loaded'][0] != lg['loaded'][1] or lg['not_updated']:
        bad.append('%s: checkpoint not fully loaded (%s, %d not updated)' % (t, lg['loaded'], lg['not_updated']))
    if stats == 'target' and (lg['stats'] is None or lg['stats'][0] != STATS_FRAMES or lg['stats'][2] != 'train'):
        bad.append('%s: AdaBN statistics %s, not %d TRAIN frames' % (t, lg['stats'], STATS_FRAMES))
    if stats == 'none' and lg['stats'] is not None:
        bad.append('%s: statistics logged on an as-trained row' % t)
    if lg['swapped'] is not None:
        bad.append('%s: %s normalization layers replaced' % (t, lg['swapped']))
    if tgt == 'p64':
        v = rule_a.get(t, {}).get('car')
        if v is None:
            return None, lg['wandb'], bad + ['%s: rule A not scored' % t]
        return v, lg['wandb'], bad
    if 'car' not in lg:
        return None, lg['wandb'], bad + ['%s: no Car block' % t]
    if len(set(lg['car_cols'])) != 1:
        bad.append('%s: three different columns on nuScenes' % t)
    return lg['car'], lg['wandb'], bad


def train_gates(row, seed, job, train_logs=TRAIN_LOGS, cal_json=CAL_JSON):
    """Problems in a training row's log against the declared layout (item 148's row gates)."""
    fs = glob.glob(os.path.join(train_logs, 'error_%d_*.txt' % job))
    if not fs:
        return ['%s s%d job %d: no training log' % (row, seed, job)]
    txt = open(fs[0], errors='replace').read().replace('\r', '\n')
    bad = []
    need = [('global batch 6 = 3 x 2', r'global batch size: 6 \(3 per GPU x 2 GPUs\)'),
            ('per-GPU BN', r'sync_bn\s+False'),
            ('seed %d' % seed, r'\]\s+seed\s+%d\b' % seed),
            ('epoch 115 evaluated', r'Epoch 115 has been evaluated')]
    sampler = seed == 668
    need.append(('ddp_sampler_seed %s' % sampler, r'ddp_sampler_seed\s+%s' % sampler))
    if row == 'L':
        m = [int(x) for x in re.findall(r'measured pandaset over \d+ frames, (\d+) pts/frame in range inside the voxel grid', txt)]
        if len(m) < 2 or abs(m[0] / 96513 - 1) > 0.01 or abs(m[1] / 15377 - 1) > 0.01:
            bad.append('L s%d job %d: calibration lines %s, not within 1%% of 96,513 / 15,377' % (seed, job, m[:2]))
    if row == 'S2':
        need.append(('SPACING_DEG 2.0', r'RING_PATTERN\.SPACING_DEG: 2\.0\b'))
        cal = json.load(open(cal_json)) if os.path.exists(cal_json) else {}
        az = cal.get('accepted_az')
        if az is None:
            bad.append('S2: no accepted azimuth step in %s' % cal_json)
        else:
            need.append(('AZ_RES_DEG %.3f' % az, r'RING_PATTERN\.AZ_RES_DEG: %s\b' % re.escape(('%.3f' % az).rstrip('0'))))
    for what, rx in need:
        if not re.search(rx, txt):
            bad.append('%s s%d job %d: log lacks %s' % (row, seed, job, what))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=R.DATA)
    ap.add_argument('--train_logs', default=TRAIN_LOGS)
    ap.add_argument('--cal', default=CAL_JSON)
    a = ap.parse_args()
    out = Path(a.out)
    status, logs, rule_a = load(out)
    problems = []
    res = dict(checks={}, rows={}, A={}, B={}, problems=problems)

    # procedure checks
    ok = True
    for row, seed, job in R.CHECKS:
        for tgt in R.TARGETS:
            for st in R.STATS:
                t = R.tag(row, tgt, st, seed, job, check=True)
                v, w, bad = value(t, status, logs, rule_a)
                rec = R.RECORDS[(row, seed, tgt, st)]
                passed = v is not None and not bad and abs(v[0] - rec) <= R.TOL
                ok &= passed
                res['checks'][t] = dict(value=v, record=rec, passed=passed, wandb=w, problems=bad)
    res['checks_passed'] = ok
    if not ok:
        problems.append('procedure checks failed: nothing is read')

    # rows: records for 666 / 667 of P and L, scored rows otherwise
    vals = {}   # (row, seed, tgt, stats) -> bev
    for (row, seed, tgt, st), rec in R.RECORDS.items():
        vals[(row, seed, tgt, st)] = rec
        res['rows']['%s_%s_%s_s%d' % (row, tgt, st, seed)] = dict(value=rec, source='record', job=R.RECORD_JOBS[(row, seed)])
    jobs = {}
    for t in sorted(status):
        chk, row, tgt, st, seed, job = R.parse_tag(t)
        if chk:
            continue
        jobs[(row, seed)] = job
        v, w, bad = value(t, status, logs, rule_a)
        problems.extend(bad)
        res['rows']['%s_%s_%s_s%d' % (row, tgt, st, seed)] = dict(value=v, wandb=w, job=job, tag=t, problems=bad)
        if v is not None and not bad:
            vals[(row, seed, tgt, st)] = v[0]
    for (row, seed), job in sorted(jobs.items()):
        problems.extend(train_gates(row, seed, job, a.train_logs, a.cal))
    if os.path.exists(a.cal):
        res['calibration'] = json.load(open(a.cal))

    def diffs(x, y, tgt, st, seeds=SEEDS):
        return [None if (x, s, tgt, st) not in vals or (y, s, tgt, st) not in vals
                else round(vals[(x, s, tgt, st)] - vals[(y, s, tgt, st)], 4) for s in seeds]

    for tgt in R.TARGETS:
        for st in R.STATS:
            k = '%s_%s' % (tgt, st)
            d = diffs('P', 'L', tgt, st)
            res['A'][k] = dict(per_seed=d, word=word(d) if ok else 'checks failed',
                               mean=round(mean(d), 2) if None not in d else None,
                               seed668_vs_666_667=None if None in d else dict(
                                   d668=d[2], low=min(d[:2]), high=max(d[:2]), inside=min(d[:2]) <= d[2] <= max(d[:2])))
            da, db = diffs('P', 'S2', tgt, st), diffs('S2', 'L', tgt, st)
            wa, wb = (word(da), word(db)) if ok else ('checks failed', 'checks failed')
            res['B'][k] = dict(a_P_minus_S2=da, b_S2_minus_L=db, word_a=wa, word_b=wb,
                               joint=joint(wa, wb) if ok and 'missing' not in (wa, wb) else None,
                               main=tgt == 'nus')
    if res.get('calibration') and res['calibration'].get('trials'):
        acc = [tr for tr in res['calibration']['trials'] if tr.get('az') == res['calibration'].get('accepted_az')]
        if acc and acc[0].get('bins_outside'):
            for st in R.STATS:
                res['B']['nus_%s' % st]['per_bin_unmatched'] = acc[0]['bins_outside']

    with open(out / 'read_item148.json', 'w') as f:
        json.dump(res, f, indent=1, default=str)
    lines = ['item 148 reader: checks %s' % ('PASSED' if ok else 'FAILED')]
    for t, c in res['checks'].items():
        lines.append('  check %s: %s against %s -> %s' % (t, c['value'], c['record'], 'ok' if c['passed'] else 'FAIL'))
    for k, v in res['A'].items():
        lines.append('A %s: P - L per seed %s -> %s (mean %s)' % (k, v['per_seed'], v['word'], v['mean']))
    for k, v in res['B'].items():
        lines.append('B %s: (a) P - S2 %s -> %s; (b) S2 - L %s -> %s; joint %s%s' % (
            k, v['a_P_minus_S2'], v['word_a'], v['b_S2_minus_L'], v['word_b'], v['joint'],
            ' [per-bin unmatched %s]' % v['per_bin_unmatched'] if v.get('per_bin_unmatched') else ''))
    lines += ['problem: %s' % p for p in problems]
    (out / 'read_item148.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0 if ok and not problems else 1


if __name__ == '__main__':
    sys.exit(main())
