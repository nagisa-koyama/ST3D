"""Item 191's reader (experiments_md 20261003_05 §5 item 191): SyncBN detectors against one GPU and per-GPU BatchNorm on two, on four targets. Standard library only.

    python3 analysis/item191_read.py --out /home/koyama/data/item191

Reading, fixed in T05 before any score. Car BEV AP at IoU 0.7 under AdaBN, M(layout) = mean over the targets and three seeds,
    r = (SyncBN - per-GPU BN) / (one GPU - per-GPU BN), over the four targets and, as r3, without PandarGT.
  like one GPU:     r >= 0.75, r3 >= 0.75, and the mean over the targets of every SyncBN seed lies below the lowest per-GPU BN seed;
  like per-GPU BN:  r <= 0.25, r3 <= 0.25, and every SyncBN seed lies above the highest one-GPU seed;
  else undecided.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item191_rows as R191  # noqa: E402
import item122_read as RD  # noqa: E402

R, SEEDS = R191.R, sorted(R191.SYNC)
mean = RD.mean


def word(sync, one, per):
    """Each: target -> three values by seed."""
    def m(v, ts):
        return mean([mean(v[t]) for t in ts])
    four = list(sync); three = [t for t in four if t != 'pgt']; r, r3 = [(m(sync, ts) - m(per, ts)) / (m(one, ts) - m(per, ts)) for ts in (four, three)]
    by_seed = {n: [mean([v[t][i] for t in four]) for i in range(3)] for n, v in (('sync', sync), ('one', one), ('per', per))}
    if min(r, r3) >= 0.75 and max(by_seed['sync']) < min(by_seed['per']):
        w = 'like one GPU'
    elif max(r, r3) <= 0.25 and min(by_seed['sync']) > max(by_seed['one']):
        w = 'like per-GPU BN'
    else:
        w = 'undecided'
    return dict(r=r, r3=r3, by_seed=by_seed, word=w)


def readings(out, item113, item122):
    status, logs, rule_a = RD.load(out); vals, problems = {}, {}
    for row in R.ROWS:
        v, bad = RD.row_values(row, status, logs, rule_a); key = (row[0], row[1], row[2], row[7])
        if v is not None:
            vals[key] = v
        if bad or v is None:
            problems[R.tag(row[0], row[1], row[2], row[3], row[7])] = bad
    res = dict(problems=problems, checks={str(k): (vals[k]['car'][0] if k in vals else None, R.RECORDED[k][0]) for k in R.RECORDED}, targets={})
    if problems:
        return res
    c, u = json.loads(Path(item113).read_text())['units']['C'], json.loads(Path(item122).read_text())['units']
    for st, k2, k1 in (('none', 'none', 'bn'), ('target', 'ada', 'bn_ada')):
        sync = {t: [vals[('B', 'bn1_' + t, s, st)]['car'][0] for s in SEEDS] for t in R.TARGETS}; one = {t: [x[0] for x in u[t][k1]] for t in R.TARGETS}; per = {t: [c[t][k2][str(s)][0] for s in SEEDS] for t in R.TARGETS}
        res['targets'][st] = dict(sync=sync, one=one, per=per)
    res['reading'] = word(*[res['targets']['target'][k] for k in ('sync', 'one', 'per')])
    res['wandb'] = {t: {s: [vals[('B', 'bn1_' + t, s, st)]['wandb'] for st in ('none', 'target')] for s in SEEDS} for t in R.TARGETS}; res['sync_3d'] = {t: [vals[('B', 'bn1_' + t, s, 'target')]['car'][1] for s in SEEDS] for t in R.TARGETS}
    return res


def report(res):
    out = ['check %s: %s (record %s)' % (k, *v) for k, v in res['checks'].items()] + ['PROBLEM %s: %s' % p for p in sorted(res['problems'].items())]
    for st, d in res['targets'].items():
        out += ['', 'AdaBN' if st == 'target' else 'as trained', '| target | 2 GPUs, per-GPU BN | 2 GPUs, SyncBN | 1 GPU | SyncBN - per-GPU | SyncBN - 1 GPU |', '|---|---|---|---|---|---|']
        out += ['| %s | %s |' % (R.TARGET_NAME[t], ' | '.join(['%.2f (%s)' % (mean(d[k][t]), ' / '.join('%.2f' % x for x in d[k][t])) for k in ('per', 'sync', 'one')] + ['%+.2f' % (mean(d['sync'][t]) - mean(d[k][t])) for k in ('per', 'one')])) for t in R.TARGETS]
    if 'reading' in res:
        q = res['reading']; out += ['', 'mean over the targets by seed: ' + '; '.join('%s %s' % (k, ' / '.join('%.2f' % x for x in v)) for k, v in q['by_seed'].items()), 'r %.2f, without PandarGT %.2f: %s' % (q['r'], q['r3'], q['word'])]
    return '\n'.join(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('--out', default='/home/koyama/data/item191'); p.add_argument('--item113', default='/home/koyama/data/item113/item113_readings.json')
    p.add_argument('--item122', default='/home/koyama/data/item122/item122_readings.json'); a = p.parse_args(); R191.install(); res = readings(a.out, a.item113, a.item122); print(report(res)); (Path(a.out) / 'item191_readings.json').write_text(json.dumps(res, indent=1, default=str)); sys.exit(1 if res['problems'] else 0)
