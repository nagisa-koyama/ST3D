"""Item 95 (experiments_md 20261003_05 §5 item 95; design fixed there before any new cell is scored): the per-range-ring
intensity map used in TRAINING as a single remedy, read on W->N and P_s->N from existing checkpoints. Item 72's swap rows
trained their source (Waymo, Pandar64) with every training point's intensity mapped onto nuScenes' per-ring distribution
(label-free); scored on nuScenes val they are source-only rows of the two pairs. Target labels score only.

    python3 analysis/item95_read.py OUTDIR ITEM84_SUMMARY [READINGS.json]

Cells per pair and seed s, nuScenes val (all objects; item 77's reader: Car BEV / 3D @0.7, Pedestrian @0.5), one log
each in OUTDIR (<pair>_<cell>_s<s>.log, written by scripts/_item95_eval_20261204.sh):
  X  the paper's x, y, z source-only control (per-GPU BN, shared frame order), rescored;
  B  item 72's O^i, raw intensity;
  T  item 72's swap row, trained on the map onto nuScenes (the remedy);
  C  B's checkpoint with nuScenes' intensity mapped onto the source's at test time (beside).
Terms per seed: D_T = T - X (the reading), M_T = T - B (the map alone: same code, BN regime and seeds), R = B - X; C - T
and C - B beside. Words: "detected (+/-)" if |mean| >= max(2, floor) with one sign at both seeds, ", sign only" added if
the seeds differ by more than 3; else "n.d.". Floors: Car 2; Pedestrian max(2, |X_666 - X_667|) of the same metric.
Verdict per pair and class (BEV): "helps" if D_T and M_T are both detected (+), "costs" if both detected (-), else "not
shown"; over the two pairs CONSISTENT if they agree, MIXED otherwise.
Procedure check (else the pair is not read): each X rescore reproduces item 84's unadapted Car BEV within 0.05.
Tests: tests/test_item95_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item77_pedestrian as i77  # noqa: E402

SEEDS = (666, 667)
# pair: {cell: {seed: job}}; X jobs are item 84's rows (its summary keys <pair>_none_<job>)
JOBS = {'w2n': dict(X={666: 31624, 667: 31811}, B={666: 37521, 667: 37663}, T={666: 37522, 667: 37678},
                    C={666: 37521, 667: 37663}),
        'p2n': dict(X={666: 26533, 667: 32124}, B={666: 37533, 667: 37691}, T={666: 37709, 667: 37713},
                    C={666: 37533, 667: 37691})}
CELLS = ('X', 'B', 'T', 'C')
PC_TOL, RULE, SPREAD = 0.05, 2.0, 3.0
TERMS = (('D_T', 'T', 'X', 'the map in training against the x, y, z control (the reading)'),
         ('M_T', 'T', 'B', 'the map alone, same code, BN regime and seeds'),
         ('R', 'B', 'X', 'raw intensity against the x, y, z control'),
         ('C-T', 'C', 'T', 'test-time map against training-time map, beside'),
         ('C-B', 'C', 'B', 'test-time map alone, beside'))
METRICS = (('car', 0, 'Car BEV'), ('car', 1, 'Car 3D'), ('ped', 0, 'Ped BEV'), ('ped', 1, 'Ped 3D'))
BESIDE = ('C-T', 'C-B')


def one_eval(path):
    if not Path(path).exists():
        return None
    ev = [e for e in i77.evaluations(i77.read_lines([str(path)])) if e['car']]
    return ev[-1] if len(ev) == 1 else None


def item84(summary):
    out = {}
    for line in Path(summary).read_text().splitlines():
        f = line.split()
        if len(f) >= 2 and not line.startswith('#'):
            try:
                out[f[0]] = float(f[1])
            except ValueError:
                pass
    return out


def word(per, floor):
    v = list(per.values())
    if len(v) < 2:
        return 'not read (one seed)'
    m = sum(v) / len(v)
    one = all(x > 0 for x in v) or all(x < 0 for x in v)
    if abs(m) >= max(RULE, floor) and one:
        return 'detected (%s)%s' % ('+' if m > 0 else '-', ', sign only' if max(v) - min(v) > SPREAD else '')
    return 'n.d.'


def verdict(d_word, m_word):
    if d_word.startswith('detected (+)') and m_word.startswith('detected (+)'):
        return 'helps'
    if d_word.startswith('detected (-)') and m_word.startswith('detected (-)'):
        return 'costs'
    return 'not shown'


def read_pair(outdir, pair, ref):
    o = Path(outdir)
    out = dict(problems=[], rows={}, terms={}, verdict={})
    rows = {s: {c: one_eval(o / f'{pair}_{c}_s{s}.log') for c in CELLS} for s in SEEDS}
    for s in SEEDS:
        for c in CELLS:
            if rows[s][c] is None:
                out['problems'].append('%s %s s%d: not scored' % (pair, c, s))
        x, key = rows[s]['X'], '%s_none_%d' % (pair, JOBS[pair]['X'][s])
        if x is not None:
            if key not in ref:
                out['problems'].append('%s: no item 84 value' % key)
            elif abs(x['car'][0] - ref[key]) > PC_TOL:
                out['problems'].append('%s X s%d rescore %.4f against item 84 %.4f' % (pair, s, x['car'][0], ref[key]))
    out['rows'] = {'%s_s%d' % (c, s): (dict(car=v['car'], ped=v['ped']) if v else None)
                   for s in SEEDS for c, v in rows[s].items()}
    if any(v is None for s in SEEDS for v in rows[s].values()):
        return out
    floor = {}
    for cls, idx, name in METRICS:
        if cls == 'car':
            floor[name] = RULE
        elif all(rows[s]['X']['ped'] is not None for s in SEEDS):
            floor[name] = max(RULE, abs(rows[666]['X']['ped'][idx] - rows[667]['X']['ped'][idx]))
    out['floor'] = floor
    for t, a, b, what in TERMS:
        for cls, idx, name in METRICS:
            if name not in floor or any(rows[s][a][cls] is None or rows[s][b][cls] is None for s in SEEDS):
                continue
            per = {s: rows[s][a][cls][idx] - rows[s][b][cls][idx] for s in SEEDS}
            w = 'beside' if t in BESIDE else ('not read' if out['problems'] else word(per, floor[name]))
            out['terms']['%s %s' % (t, name)] = dict(term=t, what=what, metric=name, per=per,
                                                     mean=sum(per.values()) / len(per), word=w)
    if not out['problems']:
        for name in ('Car BEV', 'Ped BEV'):
            d, m = out['terms'].get('D_T ' + name), out['terms'].get('M_T ' + name)
            if d and m:
                out['verdict'][name] = verdict(d['word'], m['word'])
    return out


def read(outdir, summary):
    ref = item84(summary)
    r = dict(pairs={p: read_pair(outdir, p, ref) for p in JOBS}, overall={})
    for name in ('Car BEV', 'Ped BEV'):
        v = [r['pairs'][p]['verdict'].get(name) for p in JOBS]
        if all(v):
            r['overall'][name] = ('CONSISTENT (%s)' % v[0]) if len(set(v)) == 1 else 'MIXED (%s)' % ', '.join(
                '%s %s' % (p, x) for p, x in zip(JOBS, v))
        else:
            r['overall'][name] = 'not read'
    return r


def report(r):
    L = ['item 95: the per-range-ring intensity map in training (item 72 swap rows) on nuScenes val, all objects; Car @0.7, '
         'Pedestrian @0.5; X = x, y, z control, B = raw intensity, T = trained on the map, C = B + test-time map (beside)']
    f = lambda v: '%.2f / %.2f' % tuple(v) if v else 'NA'  # noqa: E731
    for p, pr in r['pairs'].items():
        L.append('%s  jobs %s' % (p, {c: JOBS[p][c] for c in CELLS}))
        if pr['problems']:
            L.append('  NOT READ: ' + '; '.join(pr['problems']))
        for k, v in pr['rows'].items():
            L.append('  %-6s Car %s   Ped %s' % (k, f(v['car']) if v else 'NA', f(v['ped']) if v else 'NA'))
        if pr.get('floor'):
            L.append('  floors: ' + ', '.join('%s %.2f' % kv for kv in pr['floor'].items()))
        last = None
        for e in pr['terms'].values():
            if e['term'] != last:
                L.append('  %s = %s' % (e['term'], e['what']))
                last = e['term']
            L.append('    %-8s %s  mean %+.2f -> %s' % (e['metric'], '  '.join('s%d %+.2f' % kv for kv in e['per'].items()),
                                                     e['mean'], e['word']))
        for k, v in pr['verdict'].items():
            L.append('  verdict %s: %s' % (k, v))
    for k, v in r['overall'].items():
        L.append('over W->N and P_s->N, %s: %s' % (k, v))
    return '\n'.join(L)


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__)
        return 2
    r = read(argv[1], argv[2])
    print(report(r))
    if len(argv) == 4:
        Path(argv[3]).write_text(json.dumps(r, indent=1, default=str))
    return 1 if any(p['problems'] for p in r['pairs'].values()) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
