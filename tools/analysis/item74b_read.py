"""Item 74b (experiments_md 20261003_05 §5 item 74b; user 2026-11-29 「1をまずはN1で複数ペアに」, then "A" received before
15:06 JST: LN + GN now; L->N and P_f->P_s first; design fixed before any number): item 68's LN / GN swap trained on the
source of two more pairs at one seed (666), against the pair's BN source-only control without and with full AdaBN.
UDA-LEGAL rows; target labels are read for evaluation only.

    python3 analysis/item74b_read.py <l2n|pf2ps|w2n|p2n|ps2pf> SUMMARY.txt [READINGS.json]

Item 74d (the user 2026-12-02 「2 and 3」; design fixed before any number) adds w2n, p2n and ps2pf with the same words: one
seed for every reference (the controls 26398, 26533, 26389), the procedure check on both the unadapted and the AdaBN design
value, and the source reference re-scored in the successor (scripts/_item74d_eval_20261202.sh). p2n and ps2pf read the SAME
LN / GN rows (trained once on Pandar64: the two controls share their source recipe), each against its own control.

SUMMARY.txt has one line per evaluation, "label bev 3d exit wandb swapped", written by scripts/_item74b_eval_20261129.sh
(PandaSet rows: rule-A Car BEV / 3D in PandarGT's cone, from analysis/pandaset_eval_protocols.py).
Labels:
- `LN_s666`, `GN_s666`: the rows on the target (nuScenes val; Pandar64 val in the cone, rule A);
- `pc_none`, and for L->N `pc_ada`: the procedure check, the BN control re-scored on today's code, which must reproduce its
  design value (PC below) within 0.05, or nothing is read;
- `BN_ada_s666`, `BN_ada_s667` (P_f->P_s only; no AdaBN score of 29328 / 29603 existed): the BN controls under full AdaBN;
- `src_LN_s666`, `src_GN_s666`, and for L->N `src_BN_s666`, `src_BN_s667`: the source val check (Lyft val; PandarGT val in the
  cone, rule A, against R1's 81.75 / 81.50 for P_f->P_s).
Readings, item 68's words and thresholds (item68_norm_swap.word) at one seed: d = v - mean(reference),
H_v,none against BN without adaptation, H_v,ada against BN + AdaBN: "v beats BN" d >= 5 (and v above the reference mean);
"level" |d| < 3; "v is below BN" d <= -5; otherwise "no verdict". Source flag (item 68's rule): v's source score below the BN
controls' source mean minus 3. Every LN / GN row must log 34 replaced layers (the MODEL block equals item 68's).
Tests: tests/test_item74b_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item68_norm_swap import word  # noqa: E402
from item74_read import _num, parse  # noqa: E402,F401

ARMS = ('LN', 'GN')
SEED = 666
PC_TOL = 0.05
N_SWAPPED = 34
SOURCE_FLOOR = 3.0
# Design values (T05 item 74b), Car BEV AP_R40 IoU 0.7. L->N: 25835 / 27172 in-run nuScenes val; full AdaBN (target, mix 1.0,
# 1,000 strided nuScenes train frames) z4hl1gev (in job 27287) / bsi6omri (in job 27293). P_f->P_s: 29328 / 29603, rule A in the
# cone on Pandar64 val (20261017_07 §13c, protocols_Car_29331 / _29605); source R1 on PandarGT val in the cone, rule A
# (item 73's procedure check 37531).
PAIRS = {
    'l2n': dict(none=(23.1743, 25.0452), ada=(28.9313, 28.2161), pc={'pc_none': 23.1743, 'pc_ada': 28.9313},
                src_bn=None, src_rows=('src_BN_s666', 'src_BN_s667')),
    'pf2ps': dict(none=(79.66, 79.35), ada=None, pc={'pc_none': 79.66}, src_bn=(81.75, 81.50), src_rows=()),
    # Item 74d. W->N: 26398 in-run epoch 7 (node03, a6000_ada); full AdaBN a5dmw4mn (in job 27595, a6000_ada). P_s->N: 26533
    # re-scored on a6000_ada (in 28053; in-run 27.3203 on rtx8000) and its full AdaBN (28053). P_s->P_f: 26389 without and
    # with full AdaBN, rule A in PandarGT's cone (item 45's 33098, rescore_ruleA.txt).
    'w2n': dict(none=(27.6665,), ada=(27.9361,), pc={'pc_none': 27.6665, 'pc_ada': 27.9361}, src_bn=None,
                src_rows=('src_BN_s666',)),
    'p2n': dict(none=(27.3189,), ada=(24.8355,), pc={'pc_none': 27.3189, 'pc_ada': 24.8355}, src_bn=None,
                src_rows=('src_BN_s666',)),
    'ps2pf': dict(none=(71.99,), ada=(68.54,), pc={'pc_none': 71.99, 'pc_ada': 68.54}, src_bn=None,
                  src_rows=('src_BN_s666',)),
}
ADA_ROWS = ('BN_ada_s666', 'BN_ada_s667')


def _mean(v):
    return sum(v) / len(v)


def problems(pair, rows):
    p = PAIRS[pair]
    out = []
    for label, want in p['pc'].items():
        r = rows.get(label)
        if r is None or r['bev'] is None:
            out.append(f'procedure check {label} not scored')
        elif abs(r['bev'] - want) > PC_TOL:
            out.append(f'procedure check {label} {r["bev"]:.4f} against {want} (tolerance {PC_TOL})')
    need = [f'{a}_s{SEED}' for a in ARMS] + [f'src_{a}_s{SEED}' for a in ARMS] + list(p['src_rows'])
    if p['ada'] is None:
        need += list(ADA_ROWS)
    for label in need:
        r = rows.get(label)
        if r is None or r['bev'] is None:
            out.append(f'{label} not scored')
    for a in ARMS:
        r = rows.get(f'{a}_s{SEED}')
        if r is not None and r['swapped'] != str(N_SWAPPED):
            out.append(f'{a}_s{SEED} logged {r["swapped"]} replaced layers, not {N_SWAPPED}')
    return out


def readings(pair, rows):
    p = PAIRS[pair]
    bad = problems(pair, rows)
    if bad:
        return dict(pair=pair, problems=bad, refs=None,
                    arms={a: dict(H_none='not read', H_ada='not read', source='not read') for a in ARMS})
    ada = p['ada'] if p['ada'] is not None else tuple(rows[k]['bev'] for k in ADA_ROWS)
    src_bn = p['src_bn'] if p['src_bn'] is not None else tuple(rows[k]['bev'] for k in p['src_rows'])
    refs = dict(BN_none=_mean(p['none']), BN_ada=_mean(ada), BN_source=_mean(src_bn), BN_ada_seeds=list(ada),
                BN_source_seeds=list(src_bn))
    arms = {}
    for a in ARMS:
        v = rows[f'{a}_s{SEED}']['bev']
        d_none, w_none = word([v], refs['BN_none'], a)
        d_ada, w_ada = word([v], refs['BN_ada'], a)
        s = rows[f'src_{a}_s{SEED}']['bev']
        flag = s < refs['BN_source'] - SOURCE_FLOOR
        arms[a] = dict(value=v, d_none=d_none, H_none=w_none, d_ada=d_ada, H_ada=w_ada, source_value=s,
                       source='source flag' if flag else 'no source flag')
    return dict(pair=pair, problems=[], refs=refs, arms=arms)


def report(pair, rows, r):
    out = [f'item 74b, {pair}', 'label            BEV      3D  exit  W&B       swapped']
    for label, v in rows.items():
        b = 'NA' if v['bev'] is None else f'{v["bev"]:.2f}'
        z = 'NA' if v['d3'] is None else f'{v["d3"]:.2f}'
        out.append(f'{label:14s} {b:>6s} {z:>6s} {v["rc"]:5d}  {v["wandb"]:9s} {v["swapped"]}')
    if r['problems']:
        out.append('\nNOT READ:')
        out += [f'  - {p}' for p in r['problems']]
        return '\n'.join(out)
    f = r['refs']
    out.append(f'\nreferences: BN without adaptation {f["BN_none"]:.2f}, BN + AdaBN {f["BN_ada"]:.2f} '
               f'({" / ".join(f"{x:.2f}" for x in f["BN_ada_seeds"])}), BN on the source {f["BN_source"]:.2f}')
    for a, v in r['arms'].items():
        out.append(f'== {a} (seed {SEED}): target {v["value"]:.2f}, source {v["source_value"]:.2f} ({v["source"]})')
        out.append(f'  H_none: {v["H_none"]} (d {v["d_none"]:+.2f})')
        out.append(f'  H_ada:  {v["H_ada"]} (d {v["d_ada"]:+.2f})')
    return '\n'.join(out)


def main(argv):
    if len(argv) not in (3, 4) or argv[1] not in PAIRS:
        print(__doc__)
        return 2
    pair = argv[1]
    rows = parse(Path(argv[2]).read_text().splitlines())
    r = readings(pair, rows)
    print(report(pair, rows, r))
    if len(argv) == 4:
        Path(argv[3]).write_text(json.dumps(dict(rows=rows, **r), indent=1))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
