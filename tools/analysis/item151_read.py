"""Reader of item 151 (experiments_md 20261003_05 §5): EQ on P_s->P_f, the single-sweep-density control for accumulation
(item 143 analysis 2's design on this pair). ANALYSIS; target labels only score. Fixed before any EQ row trained.

    python3 analysis/item151_read.py <EQ job s666> <EQ job s667> [--out /home/koyama/data/item151]

AP = Car BEV AP_R40 at IoU 0.7, rule A in PandarGT's cone, epoch 115 (3D beside), from b1_score_rows.sh's JSONL in
<out>/score_s<seed>/: `asT_<job>` (the row's in-run predictions, as 41519 / 41520 scored the accumulation rows), `none_`,
`plain_` (full AdaBN, item 141's procedure) and `mask_` (AdaBN-cone, item 144's --bev_mask cone).

Checks (a row that fails one is not read): c1 `none` within 0.05 BEV of `asT`; c2 the scoring summary lists the three
scorings with exit 0 and rule A exit 0; c3 the plain / mask logs read 1,000 statistics frames and the mask log the cone mask;
c4 the training log: global batch 6 (3 x 2), sync_bn False, ddp_sampler_seed False, the seed, the calibration matched to
the single-sweep config inside the voxel grid, epoch 115 evaluated, no Traceback.

Words for a difference D_k at seeds 666 / 667 with mean m (item 143's, the manuscript's III-C rule): "level" if |m| < 2;
"below" if D_k <= -2 at both seeds; "above" if D_k >= +2 at both; otherwise "unresolved".
  R1 (main) EQ - ACC as trained: level -> "count not needed"; below -> "count needed"; above -> "fewer points help".
  R2 / R2c  EQ - ACC under full AdaBN / under AdaBN-cone: the same words.
  R3 / R3c  EQ as trained - S under full AdaBN / under AdaBN-cone: above -> "the margin survives"; level -> "the margin is
            lost"; below -> "reversed".
  R4a EQ - S as trained; R4b / R4bc EQ_A - S_A (full / cone): above / level / below / unresolved.
Both AdaBN variants are read with words; neither is preferred after the result.
"""
import json
import os
import re
import sys

SEEDS = (666, 667)
# Reference rows, rule A in the cone, Car BEV / 3D at 0.7, epoch 115 (records; four decimals where a JSONL holds them).
ACC = {   # 41381 / 41382 (items 138 (i), 141, 144)
    666: dict(job=41381, asT=(80.5399, 66.2606), plain=(74.5088, 51.9063), mask=(76.5558, 61.6707)),
    667: dict(job=41382, asT=(81.0120, 66.1147), plain=(73.3289, 51.8419), mask=(77.9173, 62.9307)),
}
S = {     # 26389 / 32124 (B1 scoring; items 45, 84, 144); two decimals where only the protocol table holds them
    666: dict(job=26389, asT=(71.99, 51.90), plain=(68.54, 40.12), mask=(74.49, 57.62)),
    667: dict(job=32124, asT=(69.27, 49.48), plain=(72.49, 50.03), mask=(74.7785, 54.3053)),
}
WORDS_R1 = {'level': 'count not needed', 'below': 'count needed', 'above': 'fewer points help', 'unresolved': 'unresolved'}
WORDS_R3 = {'above': 'the margin survives', 'level': 'the margin is lost', 'below': 'reversed', 'unresolved': 'unresolved'}
LOGS = '/home/koyama/code/ST3D/tools/logs'


def word(d):
    """item 143's word for per-seed differences d (two values)."""
    m = sum(d) / len(d)
    if abs(m) < 2:
        return 'level'
    if all(x <= -2 for x in d):
        return 'below'
    if all(x >= 2 for x in d):
        return 'above'
    return 'unresolved'


def jsonl_value(path):
    with open(path) as f:
        d = json.loads(f.readline())
    return d['bev_moderate@0.7'], d['3d_moderate@0.7']


def train_gates(job, seed, logs=LOGS):
    """Problems in an EQ row's training log against the declared layout (c4)."""
    err = [f for f in os.listdir(logs) if f.startswith('error_%d_' % job)]
    if not err:
        return ['job %d: no error log' % job]
    text = open(os.path.join(logs, err[0]), errors='replace').read().replace('\r', '\n')
    need = [('global batch 6', r'global batch size: 6 \(3 per GPU x 2 GPUs\)'), ('per-GPU BN', r'sync_bn\s+False'),
            ('no ddp_sampler_seed', r'ddp_sampler_seed\s+False'), ('seed %d' % seed, r'INFO\]\s+seed\s+%d\b' % seed),
            ('matched to the single-sweep config',
             r'matched to the SOURCE of cfgs/da-ieee-access/centerpoint-pandaset-spin2flash\.yaml'),
            ('epoch 115 evaluated', r'Epoch 115 has been evaluated')]
    bad = ['job %d: %s missing' % (job, k) for k, rx in need if not re.search(rx, text)]
    if 'Traceback' in text:
        bad.append('job %d: Traceback' % job)
    return bad


def read(jobs, out):
    res = dict(rows={}, checks={}, problems=[], readings={})
    eq = {}
    for seed, job in zip(SEEDS, jobs):
        d = os.path.join(out, 'score_s%d' % seed)
        v = {}
        for sc in ('asT', 'none', 'plain', 'mask'):
            p = os.path.join(d, '%s_%d_Car.jsonl' % (sc, job))
            if os.path.exists(p):
                v[sc] = jsonl_value(p)
            else:
                res['problems'].append('seed %d: %s missing' % (seed, p))
        summ = os.path.join(d, 'summary.txt')
        lines = open(summ).read().splitlines() if os.path.exists(summ) else []
        for sc in ('none', 'plain', 'mask'):
            m = [ln for ln in lines if ln.startswith(sc + ' ')]
            if not m or m[-1].split()[3] != '0':
                res['problems'].append('seed %d: scoring %s not exit 0' % (seed, sc))
            else:
                v.setdefault('wandb', {})[sc] = m[-1].split()[4]
        if not any(ln == 'exit 0 rule A' for ln in lines):
            res['problems'].append('seed %d: rule A not exit 0' % seed)
        for sc in ('plain', 'mask'):
            lg = os.path.join(d, sc + '.log')
            t = open(lg, errors='replace').read() if os.path.exists(lg) else ''
            if not re.search(r'\[adabn\] statistics from 1000 of \d+ train frames of PandasetDataset', t):
                res['problems'].append('seed %d: %s log does not show 1,000 statistics frames' % (seed, sc))
            if sc == 'mask' and not re.search(r'\[adabn\] BEV mask: cone of 60 deg', t):
                res['problems'].append('seed %d: mask log shows no BEV mask' % seed)
        if 'asT' in v and 'none' in v:
            gap = abs(v['none'][0] - v['asT'][0])
            res['checks']['c1_s%d' % seed] = dict(none=v['none'][0], asT=v['asT'][0], gap=round(gap, 4), passed=gap <= 0.05)
            if gap > 0.05:
                res['problems'].append('seed %d: c1 none - asT %.4f > 0.05' % (seed, gap))
        res['problems'].extend(train_gates(job, seed))
        eq[seed] = v
        res['rows'][seed] = dict(job=job, **{k: v.get(k) for k in ('asT', 'none', 'plain', 'mask', 'wandb')})
    if res['problems']:
        return res

    def diffs(a, b, i=0):
        return [round(a(s)[i] - b(s)[i], 4) for s in SEEDS]

    spec = [('R1', 'EQ - ACC as trained', lambda s: eq[s]['asT'], lambda s: ACC[s]['asT'], WORDS_R1),
            ('R2', 'EQ - ACC, full AdaBN', lambda s: eq[s]['plain'], lambda s: ACC[s]['plain'], WORDS_R1),
            ('R2c', 'EQ - ACC, AdaBN-cone', lambda s: eq[s]['mask'], lambda s: ACC[s]['mask'], WORDS_R1),
            ('R3', 'EQ as trained - S full AdaBN', lambda s: eq[s]['asT'], lambda s: S[s]['plain'], WORDS_R3),
            ('R3c', 'EQ as trained - S AdaBN-cone', lambda s: eq[s]['asT'], lambda s: S[s]['mask'], WORDS_R3),
            ('R4a', 'EQ - S as trained', lambda s: eq[s]['asT'], lambda s: S[s]['asT'], None),
            ('R4b', 'EQ - S, full AdaBN', lambda s: eq[s]['plain'], lambda s: S[s]['plain'], None),
            ('R4bc', 'EQ - S, AdaBN-cone', lambda s: eq[s]['mask'], lambda s: S[s]['mask'], None)]
    for key, what, a, b, words in spec:
        d, d3 = diffs(a, b, 0), diffs(a, b, 1)
        w = word(d)
        res['readings'][key] = dict(what=what, bev=d, mean=round(sum(d) / 2, 4), word=w,
                                    reading=words[w] if words else w, bev_3d_beside=d3)
    return res


def main(argv):
    jobs = [int(x) for x in argv[:2]]
    out = argv[argv.index('--out') + 1] if '--out' in argv else '/home/koyama/data/item151'
    res = read(jobs, out)
    lines = ['item 151 reader: %s' % ('PROBLEMS' if res['problems'] else 'checks PASSED')]
    for p in res['problems']:
        lines.append('  problem: ' + p)
    for s, r in res['rows'].items():
        lines.append('  EQ s%d job %d: asT %s none %s plain %s mask %s W&B %s'
                     % (s, r['job'], r['asT'], r['none'], r['plain'], r['mask'], r['wandb']))
    for k, r in res['readings'].items():
        lines.append('%s %s: %s (mean %+.2f) -> %s; 3D %s' % (k, r['what'], r['bev'], r['mean'], r['reading'],
                                                             r['bev_3d_beside']))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'read_item151.json'), 'w') as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(out, 'read_item151.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 1 if res['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
