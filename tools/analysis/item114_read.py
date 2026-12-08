"""Item 114 (experiments_md 20261003_05 §5 item 114; this session's user 2026-12-08 「S1」; design fixed 2026-12-08 21:15 JST,
before any row or number): the layer-normalised (LN) source-only detector of items 74b / 74d at a second seed (667) on
L->N, P_f->P_s, W->N, P_s->N and P_s->P_f, read at two seeds against the pair's BN source-only detector with full AdaBN
(H_ada) and without adaptation (H_none). UDA-LEGAL rows; target labels are read for evaluation only.

    python3 analysis/item114_read.py <l2n|pf2ps|w2n|p2n|ps2pf> SUMMARY_666 SUMMARY_667 [READINGS.json]

SUMMARY_666 is item 74b's / 74d's summary (labels below, per pair); SUMMARY_667 is written by
scripts/_item114_eval_20261208.sh with the labels of S667. Each line is "label bev 3d exit wandb swapped" (PandaSet rows:
rule-A Car BEV / 3D, in PandarGT's cone where the pair is scored there).

Procedure check (PC): the seed-667 BN reference re-scored without adaptation (W->N: 26398) must be within 0.05 of its
record, or the pair is not read. Every LN row must log 34 replaced layers and every BN row none; every step must exit 0.

Reading, the manuscript's rule (III-C), per reference: d_k = LN_k - ref_k at seeds 666 and 667;
  mean >= +2 and d_k > 0 at both seeds -> "LN above"; mean <= -2 and d_k < 0 at both -> "LN below";
  |mean| < 2 -> "within 2 AP"; otherwise -> "not interpreted" (the sign differs between seeds).
A row whose two seeds differ by more than 3 AP is unstable (III-C) and is printed with its per-seed values.
Beside, without changing the word: item 74b's words (item68_norm_swap.word: "LN beats BN" d >= 5 with every LN seed above the
reference mean, "level" |d| < 3, "LN is below BN" d <= -5, else "no verdict"), the source flag (the LN mean on the source
val below the BN mean there by more than 3), 3D, and the earlier full-AdaBN record of the seed-667 reference.
Tests: tests/test_item114_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item68_norm_swap import word  # noqa: E402
from item74_read import parse  # noqa: E402

PC_TOL = 0.05
BAR = 2.0
UNSTABLE = 3.0
SOURCE_FLOOR = 3.0
N_SWAPPED = '34'
ROLES = ('LN', 'none', 'ada', 'src_LN', 'src_BN')
LN_ROLES = ('LN', 'src_LN')
S667 = dict(LN='LN_s667', none='BN_none_s667', ada='BN_ada_s667', src_LN='src_LN_s667', src_BN='src_BN_s667')
_S666 = dict(LN='LN_s666', none='pc_none', ada='pc_ada', src_LN='src_LN_s666', src_BN='src_BN_s666')
# Per pair: the seed-666 labels (items 74b / 74d), the procedure check (label in SUMMARY_667, record), the earlier full-AdaBN
# record of the seed-667 reference (beside only), and a seed-666 source value given as a record where 74b scored none.
# Records: 27172 in-run 25.0452 and AdaBN 28.2161 (bsi6omri, job 27293); 29603 rule A in the cone 79.35 (20261017_07 §13c) and
# AdaBN 50.55 (item 74b, job 37571); 32124 on nuScenes 27.3750 / 25.3529 and on PandarGT in the cone 69.27 / 72.49 (item 84,
# job 38003); 26398 27.6692 (item 74d's re-scoring, job 37985); R1 29328 on PandarGT val in the cone 81.75 (item 74b).
PAIRS = {
    'l2n': dict(s666=dict(_S666), pc=('BN_none_s667', 25.0452), ada_record=28.2161, src_bn_666=None),
    'pf2ps': dict(s666=dict(_S666, ada='BN_ada_s666', src_BN=None), pc=('BN_none_s667', 79.35), ada_record=50.55,
                  src_bn_666=81.75),
    'w2n': dict(s666=dict(_S666), pc=('pc_none', 27.6692), ada_record=None, src_bn_666=None),
    'p2n': dict(s666=dict(_S666), pc=('BN_none_s667', 27.3750), ada_record=25.3529, src_bn_666=None),
    'ps2pf': dict(s666=dict(_S666), pc=('BN_none_s667', 69.27), ada_record=72.49, src_bn_666=None),
}


def word_iii_c(d):
    """The manuscript's 2-AP rule (III-C) on the per-seed differences d."""
    m = sum(d) / len(d)
    if m >= BAR and all(x > 0 for x in d):
        return m, 'LN above'
    if m <= -BAR and all(x < 0 for x in d):
        return m, 'LN below'
    if abs(m) < BAR:
        return m, 'within 2 AP'
    return m, 'not interpreted'


def _row(rows, label):
    r = rows.get(label) if label else None
    return r if r is not None and r['bev'] is not None else None


def problems(pair, rows666, rows667):
    p = PAIRS[pair]
    out = []
    lab, want = p['pc']
    r = _row(rows667, lab)
    if r is None:
        out.append(f'procedure check {lab} not scored')
    else:
        if abs(r['bev'] - want) > PC_TOL:
            out.append(f'procedure check {lab} {r["bev"]:.4f} against {want} (tolerance {PC_TOL})')
        if lab not in S667.values() and r['rc'] != 0:
            out.append(f'procedure check {lab} exited {r["rc"]}')
    for seed, rows, labels in ((666, rows666, p['s666']), (667, rows667, S667)):
        for role in ROLES:
            label = labels[role]
            if label is None:
                continue
            r = _row(rows, label)
            if r is None:
                out.append(f'seed {seed} {role} ({label}) not scored')
                continue
            if r['rc'] != 0:
                out.append(f'seed {seed} {role} ({label}) exited {r["rc"]}')
            if role in LN_ROLES and r['swapped'] != N_SWAPPED:
                out.append(f'seed {seed} {role} ({label}) logged {r["swapped"]} replaced layers, not {N_SWAPPED}')
            if role not in LN_ROLES and r['swapped'] != 'NA':
                out.append(f'seed {seed} {role} ({label}) is a BN row but logged {r["swapped"]} replaced layers')
    return out


def _vals(pair, rows666, rows667, role, key='bev'):
    p = PAIRS[pair]
    lab = p['s666'][role]
    v666 = p['src_bn_666'] if lab is None else rows666[lab][key]
    return [v666, rows667[S667[role]][key]]


def readings(pair, rows666, rows667):
    bad = problems(pair, rows666, rows667)
    if bad:
        return dict(pair=pair, problems=bad, H_ada='not read', H_none='not read')
    v = {role: _vals(pair, rows666, rows667, role) for role in ROLES}
    out = dict(pair=pair, problems=[], values=v)
    for ref in ('ada', 'none'):
        d = [a - b for a, b in zip(v['LN'], v[ref])]
        m, w = word_iii_c(d)
        d74, w74 = word(v['LN'], sum(v[ref]) / 2, 'LN')
        d3 = [a - b for a, b in zip(_vals(pair, rows666, rows667, 'LN', 'd3'), _vals(pair, rows666, rows667, ref, 'd3'))]
        out['H_' + ref] = w
        out['H_' + ref + '_detail'] = dict(d=d, mean=m, item74b_word=w74, item74b_d=d74, d3=d3, mean3d=sum(d3) / 2)
    out['unstable'] = {role: v[role] for role in ('LN', 'none', 'ada') if abs(v[role][0] - v[role][1]) > UNSTABLE}
    src_ln, src_bn = sum(v['src_LN']) / 2, sum(v['src_BN']) / 2
    out['source'] = 'source flag' if src_ln < src_bn - SOURCE_FLOOR else 'no source flag'
    out['source_detail'] = dict(LN=src_ln, BN=src_bn)
    rec = PAIRS[pair]['ada_record']
    out['ada_record'] = None if rec is None else dict(record=rec, rescored=v['ada'][1], diff=v['ada'][1] - rec)
    return out


def report(pair, rows666, rows667, r):
    out = [f'item 114, {pair}: LN source-only at seeds 666 / 667 against BN + full AdaBN and BN without adaptation',
           'seed 667 rows: label            BEV      3D  exit  W&B       swapped']
    for label, x in rows667.items():
        b = 'NA' if x['bev'] is None else f'{x["bev"]:.4f}'
        z = 'NA' if x['d3'] is None else f'{x["d3"]:.4f}'
        out.append(f'  {label:22s} {b:>8s} {z:>8s} {x["rc"]:4d}  {x["wandb"]:9s} {x["swapped"]}')
    if r['problems']:
        out.append('\nNOT READ:')
        out += [f'  - {p}' for p in r['problems']]
        return '\n'.join(out)
    v = r['values']
    out.append('\nCar BEV, seed 666 / 667 (mean):')
    for role in ROLES:
        out.append(f'  {role:7s} {v[role][0]:7.2f} / {v[role][1]:7.2f}  ({sum(v[role]) / 2:.2f})')
    for ref, name in (('ada', 'BN + full AdaBN'), ('none', 'BN without adaptation')):
        x = r['H_' + ref + '_detail']
        out.append(f'H_{ref} (LN against {name}): {r["H_" + ref]}  (d {x["d"][0]:+.2f} / {x["d"][1]:+.2f}, mean '
                   f'{x["mean"]:+.2f}; beside: item 74b "{x["item74b_word"]}", 3D mean {x["mean3d"]:+.2f})')
    if r['unstable']:
        out.append('unstable (seeds more than 3 AP apart): ' + '; '.join(
            f'{k} {a:.2f} / {b:.2f}' for k, (a, b) in r['unstable'].items()))
    s = r['source_detail']
    out.append(f'source: LN {s["LN"]:.2f} against BN {s["BN"]:.2f}: {r["source"]}')
    if r['ada_record']:
        a = r['ada_record']
        out.append(f'seed-667 BN + AdaBN re-scored {a["rescored"]:.4f}, earlier record {a["record"]} (diff {a["diff"]:+.4f}; '
                   'beside, no gate)')
    return '\n'.join(out)


def main(argv):
    if len(argv) not in (4, 5) or argv[1] not in PAIRS:
        print(__doc__)
        return 2
    pair = argv[1]
    rows666 = parse(Path(argv[2]).read_text().splitlines())
    rows667 = parse(Path(argv[3]).read_text().splitlines())
    r = readings(pair, rows666, rows667)
    print(report(pair, rows666, rows667, r))
    if len(argv) == 5:
        Path(argv[4]).write_text(json.dumps(dict(rows666=rows666, rows667=rows667, **r), indent=1))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
