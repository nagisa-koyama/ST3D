"""Item 83 (experiments_md 20261003_05 §5 item 83; the paper session's request, its user 2026-12-02 「主張に影響が大きいので
優先的に進めましょう」; this session's user approved two seeds; design fixed before any row): the lattice term L - P (h^eq - h^lat)
and the density term O - C1 (O - h^den) on KITTI and Pandar64 with every BN replaced by item 68's per-element LayerNorm.
ANALYSIS: target labels train every row.

    python3 analysis/item83_read.py <KITTI|Pandar64> SUMMARY.txt [READINGS.json]

SUMMARY.txt: one line per LN row, "label bev 3d exit wandb swapped" (labels O_s666, P_s667, ...), written by
scripts/_item83_eval_20261202.sh: Car BEV AP_R40 at IoU 0.7; KITTI val moderate with the camera-FOV filter; Pandar64 val
rule A, 360 deg.

Readings (T05 item 83). t_LN = the two-seed mean of the per-seed LN terms (paired by seed); t_BN and t_A = Table S1's BN
term as trained and under full AdaBN (REF, item 77's manifest); g = t_BN - t_A; r = (t_LN - t_A) / g.
- r <= 1/3 "near the AdaBN term" (r < 0: "at or below the AdaBN term"); r >= 2/3 "near the as-trained BN term" (r > 1: "at or
  above the as-trained term"); otherwise "between".
- Each seed's r (its LN term against the two-seed t_A and g); if the two fall in different thirds, "seeds disagree".
- The LN term's own Table S1 word (item82_bootstrap.table_word).
- Oracle check: if mean O_LN < mean O_BN - 3, every word of the target is marked "LN oracle weaker by x", and each term is
  also printed as a share of its own oracle.
A term is not read if any of its rows is missing, unscored or logged other than 34 replaced layers.
Tests: tests/test_item83_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item74_read import parse  # noqa: E402

SEEDS = (666, 667)
N_SWAPPED = '34'
WEAK = 3.0
# Table S1's BN rows, Car BEV per seed (666, 667), as trained and under full AdaBN (item 77's manifest, recorded values).
REF = {
    'KITTI': dict(bn=dict(O=(80.33, 78.79), P=(19.77, 22.73), L=(68.09, 51.86), C1=(58.21, 66.16)),
                  ada=dict(O=(80.31, 78.81), P=(69.40, 69.85), L=(78.02, 79.11), C1=(78.90, 77.26))),
    'Pandar64': dict(bn=dict(O=(81.67, 81.85), P=(26.36, 29.13), L=(62.22, 64.20), C1=(62.43, 64.72)),
                     ada=dict(O=(81.60, 81.76), P=(73.04, 73.02), L=(78.08, 78.10), C1=(78.29, 78.11))),
}
TERMS = (('lattice L - P', 'L', 'P'), ('density O - C1', 'O', 'C1'))


def table_word(per):
    """Table S1's rule (the same as item82_bootstrap.table_word): two seeds, |mean| >= 2 with one sign, 'sign only' if the
    seeds differ by more than 3; one seed, |value| >= 3."""
    v = list(per.values())
    if len(v) >= 2:
        m = sum(v) / len(v)
        one = all(x > 0 for x in v) or all(x < 0 for x in v)
        if abs(m) >= 2 and one:
            return 'detected, sign only' if max(v) - min(v) > 3 else 'detected'
        return 'n.d.'
    if len(v) == 1:
        return 'detected' if abs(v[0]) >= 3 else 'n.d.'
    return 'not read'


def _mean(v):
    return sum(v) / len(v)


def third(r):
    if r <= 1 / 3:
        return 'at or below the AdaBN term' if r < 0 else 'near the AdaBN term'
    if r >= 2 / 3:
        return 'at or above the as-trained term' if r > 1 else 'near the as-trained BN term'
    return 'between'


def _bucket(r):
    return 0 if r <= 1 / 3 else (2 if r >= 2 / 3 else 1)


def ln_values(rows, key):
    """{seed: Car BEV} of the LN rows that were scored and swapped 34 layers; plus the problems found."""
    out, bad = {}, []
    for s in SEEDS:
        r = rows.get(f'{key}_s{s}')
        if r is None or r['bev'] is None:
            bad.append(f'{key}_s{s} not scored')
        elif r['swapped'] != N_SWAPPED:
            bad.append(f'{key}_s{s} logged {r["swapped"]} replaced layers, not {N_SWAPPED}')
        else:
            out[s] = r['bev']
    return out, bad


def readings(target, rows):
    ref = REF[target]
    res = dict(target=target, terms={}, oracle=None, problems=[])
    o_ln, bad = ln_values(rows, 'O')
    o_bn = _mean(ref['bn']['O'])
    weak = None
    if len(o_ln) == len(SEEDS):
        d = _mean(list(o_ln.values())) - o_bn
        weak = -d if d < -WEAK else None
        res['oracle'] = dict(O_LN=o_ln, O_LN_mean=_mean(list(o_ln.values())), O_BN_mean=o_bn, d=d,
                             flag=('LN oracle weaker by %.2f' % -d) if weak else 'no flag')
    for name, a, b in TERMS:
        va, pa = ln_values(rows, a)
        vb, pb = ln_values(rows, b)
        probs = sorted(set(pa + pb))
        t_bn = [x - y for x, y in zip(ref['bn'][a], ref['bn'][b])]
        t_a = [x - y for x, y in zip(ref['ada'][a], ref['ada'][b])]
        tb, ta = _mean(t_bn), _mean(t_a)
        g = tb - ta
        entry = dict(t_BN=t_bn, t_A=t_a, t_BN_mean=tb, t_A_mean=ta, g=g)
        if probs:
            entry.update(word='not read', problems=probs)
            res['problems'] += probs
            res['terms'][name] = entry
            continue
        per = {s: va[s] - vb[s] for s in SEEDS}
        t_ln = _mean(list(per.values()))
        r = (t_ln - ta) / g
        r_seed = {s: (v - ta) / g for s, v in per.items()}
        w = third(r)
        if len({_bucket(x) for x in r_seed.values()}) > 1:
            w += ', seeds disagree'
        if weak:
            w += ', LN oracle weaker by %.2f' % weak
        entry.update(per=per, t_LN=t_ln, r=r, r_seed=r_seed, word=w, table_word=table_word(per), problems=[])
        if weak:
            o_bn_s = dict(zip(SEEDS, ref['bn']['O']))
            entry['share_LN'] = {s: per[s] / o_ln[s] for s in SEEDS}
            entry['share_BN'] = {s: t / o_bn_s[s] for s, t in zip(SEEDS, t_bn)}
        res['terms'][name] = entry
    res['problems'] = sorted(set(res['problems'] + bad))
    return res


def report(target, rows, res):
    out = [f'item 83, {target}: Car BEV AP_R40 @0.7, LN rows', 'label        BEV      3D  exit  W&B       swapped']
    for label, v in rows.items():
        b = 'NA' if v['bev'] is None else f'{v["bev"]:.2f}'
        z = 'NA' if v['d3'] is None else f'{v["d3"]:.2f}'
        out.append(f'{label:10s} {b:>6s} {z:>6s} {v["rc"]:5d}  {v["wandb"]:9s} {v["swapped"]}')
    o = res['oracle']
    out.append('')
    out.append('oracle: not read' if o is None else
               'oracle: O_LN %s (mean %.2f) against O_BN mean %.2f, d %+.2f -> %s' % (
                   ' / '.join('%.2f' % x for x in o['O_LN'].values()), o['O_LN_mean'], o['O_BN_mean'], o['d'], o['flag']))
    for name, e in res['terms'].items():
        out.append(f'\n== {name}: BN as trained {e["t_BN_mean"]:.2f} ({" / ".join(f"{x:.2f}" for x in e["t_BN"])}), '
                   f'BN under AdaBN {e["t_A_mean"]:.2f} ({" / ".join(f"{x:.2f}" for x in e["t_A"])}), g {e["g"]:.2f}')
        if e['problems']:
            out.append('  NOT READ: ' + '; '.join(e['problems']))
            continue
        out.append('  LN term %s, mean %.2f -> r %.3f (seeds %s) -> %s' % (
            ' / '.join('s%d %+.2f' % (s, v) for s, v in e['per'].items()), e['t_LN'], e['r'],
            ' / '.join('%.3f' % x for x in e['r_seed'].values()), e['word']))
        out.append('  Table S1 word for the LN term: %s' % e['table_word'])
        if 'share_LN' in e:
            out.append('  shares of the own oracle: LN %s; BN %s' % (
                ' / '.join('%.3f' % x for x in e['share_LN'].values()),
                ' / '.join('%.3f' % x for x in e['share_BN'].values())))
    return '\n'.join(out)


def main(argv):
    if len(argv) not in (3, 4) or argv[1] not in REF:
        print(__doc__)
        return 2
    rows = parse(Path(argv[2]).read_text().splitlines())
    res = readings(argv[1], rows)
    print(report(argv[1], rows, res))
    if len(argv) == 4:
        Path(argv[3]).write_text(json.dumps(dict(rows=rows, **res), indent=1, default=str))
    return 1 if res['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
