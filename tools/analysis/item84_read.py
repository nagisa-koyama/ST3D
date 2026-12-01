"""Item 84 (experiments_md 20261003_05 §5 item 84; the paper session's request, its user 2026-12-02 「実ペアの AdaBN の seed
追加を頼んでください」; design fixed before any number): test-time AdaBN on more seeds of the existing source-only controls of
the real pairs in Section V-C / Fig. 3. Evaluation only; ANALYSIS (target labels score only).

    python3 analysis/item84_read.py SUMMARY.txt [READINGS.json]

SUMMARY.txt: "label bev 3d exit wandb swapped" per evaluation, label = <pair>_<none|ada>_<job>, written by
scripts/_item84_eval_20261202.sh. Car BEV AP_R40 at IoU 0.7: Waymo val (every 5th frame, KITTI metric), nuScenes val,
PandarGT val under rule A in its cone. AdaBN = adabn_eval.sh `target 1.0`: 1,000 strided target TRAIN clouds, all layers.

Per pair: d_s = AdaBN - unadapted at each seed; the paper's rule on the seeds of the pair's layout: "detectable" if |mean d|
>= 2 with one sign at every seed, else "not detectable"; the per-seed range is printed beside. A pair whose procedure check
(the design control re-scored, both values within 0.05 of the paper's) fails or whose rows are missing is not read. Rows
marked `beside` (a second run at the same seed, or 1 x 6 W->N) are printed, not counted.
Tests: tests/test_item84_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item74_read import parse  # noqa: E402

PC_TOL = 0.05
RULE = 2.0
# seeds: {seed: job} counted in the reading; pc: {(stat, job): paper value}; beside: {name: job}.
PAIRS = {
    'n2w': dict(name='N→W (2 × 3, epoch 20)', seeds={666: 25743, 667: 31818, 668: 32207},
                pc={('none', 25743): 2.2001, ('ada', 25743): 45.3004}, beside={}),
    'p2n': dict(name='P_s→N (2 × 3, epoch 115)', seeds={666: 26533, 667: 32124},
                pc={('none', 26533): 27.3189, ('ada', 26533): 24.8355}, beside={'seed 666, second run (26389)': 26389}),
    'pf': dict(name='P_s→P_f (2 × 3, epoch 115; rule A in the cone)', seeds={666: 26389, 667: 32124},
               pc={('none', 26389): 71.99, ('ada', 26389): 68.54}, beside={'seed 666, second run (26533)': 26533}),
    'w2n': dict(name='W→N (Waymo oracles O2 at 2 × 3, epoch 7; the paper\'s 26398 is 1 × 6)', seeds={666: 31624, 667: 31811},
                pc={('none', 26398): 27.6665, ('ada', 26398): 27.9361}, beside={'1 x 6, the paper\'s control (26398)': 26398}),
}


def word(d):
    v = list(d.values())
    if len(v) < 2:
        return 'not read (one seed)'
    m = sum(v) / len(v)
    one = all(x > 0 for x in v) or all(x < 0 for x in v)
    return 'detectable (%s)' % ('+' if m > 0 else '-') if abs(m) >= RULE and one else 'not detectable'


def _get(rows, pair, stat, job):
    r = rows.get(f'{pair}_{stat}_{job}')
    return None if r is None else r


def read_pair(pair, rows):
    p = PAIRS[pair]
    out = dict(name=p['name'], problems=[], per={}, beside={})
    for (stat, job), want in p['pc'].items():
        r = _get(rows, pair, stat, job)
        if r is None or r['bev'] is None:
            out['problems'].append(f'procedure check {pair}_{stat}_{job} not scored')
        elif abs(r['bev'] - want) > PC_TOL:
            out['problems'].append(f'procedure check {pair}_{stat}_{job} {r["bev"]:.4f} against {want} (tolerance {PC_TOL})')
    for s, job in p['seeds'].items():
        a, b = _get(rows, pair, 'none', job), _get(rows, pair, 'ada', job)
        if a is None or b is None or a['bev'] is None or b['bev'] is None:
            out['problems'].append(f'seed {s} ({job}) not scored')
            continue
        out['per'][s] = dict(job=job, none=(a['bev'], a['d3']), ada=(b['bev'], b['d3']), d=b['bev'] - a['bev'])
    for name, job in p['beside'].items():
        a, b = _get(rows, pair, 'none', job), _get(rows, pair, 'ada', job)
        if a and b and a['bev'] is not None and b['bev'] is not None:
            out['beside'][name] = dict(job=job, none=(a['bev'], a['d3']), ada=(b['bev'], b['d3']), d=b['bev'] - a['bev'])
    if out['problems']:
        out['word'] = 'not read'
        return out
    d = {s: v['d'] for s, v in out['per'].items()}
    out.update(mean_d=sum(d.values()) / len(d), range_d=max(d.values()) - min(d.values()), word=word(d))
    return out


def report(res):
    out = ['item 84: test-time AdaBN on more seeds of the real pairs\' source-only controls (Car BEV / 3D AP_R40 @0.7)']
    for pair, r in res.items():
        out.append(f'\n== {r["name"]}')
        f = lambda v: '%.2f / %.2f' % v if v[1] is not None else '%.2f / NA' % v[0]  # noqa: E731
        for s, v in r['per'].items():
            out.append(f'  seed {s} ({v["job"]}): unadapted {f(v["none"])}, AdaBN {f(v["ada"])}, d {v["d"]:+.2f}')
        for name, v in r['beside'].items():
            out.append(f'  beside, {name}: unadapted {f(v["none"])}, AdaBN {f(v["ada"])}, d {v["d"]:+.2f}')
        if r['problems']:
            out.append('  NOT READ: ' + '; '.join(r['problems']))
        else:
            out.append(f'  mean d {r["mean_d"]:+.2f} over {len(r["per"])} seeds (range {r["range_d"]:.2f}) -> {r["word"]}')
    return '\n'.join(out)


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    rows = parse(Path(argv[1]).read_text().splitlines())
    res = {p: read_pair(p, rows) for p in PAIRS}
    print(report(res))
    if len(argv) == 3:
        Path(argv[2]).write_text(json.dumps(res, indent=1, default=str))
    return 1 if any(r['problems'] for r in res.values()) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
