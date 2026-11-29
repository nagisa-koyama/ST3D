"""Item 74c (experiments_md 20261003_05 §5 item 74c; user 2026-11-29 「frame-LNも実施できる？」, then 「1で、74bのGNコーン版の次に」;
design fixed before any number): frame-LN (GroupNorm with one group, Wu & He's LN) trained on the source of N->K, L->N and
P_f->P_s at one seed (666), against each pair's BN source-only control without and with full AdaBN. UDA-LEGAL rows; target
labels are read for evaluation only.

    python3 analysis/item74c_read.py <n2k|l2n|pf2ps> SUMMARY.txt [READINGS.json]

SUMMARY.txt: one line per evaluation, "label bev 3d exit wandb swapped" (scripts/_item74c_eval_20261129.sh; KITTI: the
moderate column; PandaSet rows: rule A in PandarGT's cone). Labels: `fLN_s666` (the row on the target), `src_fLN_s666` (on the
source val), `pc_none` / `pc_ada` (the procedure check), `BN_ada_s666` / `BN_ada_s667` (P_f->P_s), `src_BN_s666` /
`src_BN_s667` (L->N).
Readings: item 74b's (item 68's words and thresholds at one seed; source flag at the BN controls' source mean minus 3), arm
"frame-LN". References: N->K item 68's (41a's three BN seeds, 37465), L->N and P_f->P_s item 74b's (item74b_read.PAIRS).
Tests: tests/test_item74c_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item68_norm_swap import word  # noqa: E402
from item74_read import parse  # noqa: E402
from item74b_read import ADA_ROWS, N_SWAPPED, PAIRS as PAIRS_74B, PC_TOL, SOURCE_FLOOR  # noqa: E402

ARM, LABEL, SEED = 'frame-LN', 'fLN', 666
PAIRS = {
    # 41a's BN rows (32373 / 32411 / 32434, epoch 20) on KITTI val, moderate, as item 68 read them (37465): without adaptation,
    # full AdaBN; their in-run nuScenes val as the source
    'n2k': dict(none=(35.4755, 34.8596, 44.1218), ada=(63.0041, 66.7336, 67.7292), pc={'pc_none': 35.4755, 'pc_ada': 63.0041},
                src_bn=(44.8095, 44.8379, 45.1822), src_rows=()),
    'l2n': PAIRS_74B['l2n'],
    'pf2ps': PAIRS_74B['pf2ps'],
}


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
    need = [f'{LABEL}_s{SEED}', f'src_{LABEL}_s{SEED}'] + list(p['src_rows']) + (list(ADA_ROWS) if p['ada'] is None else [])
    for label in need:
        r = rows.get(label)
        if r is None or r['bev'] is None:
            out.append(f'{label} not scored')
    r = rows.get(f'{LABEL}_s{SEED}')
    if r is not None and r['swapped'] != str(N_SWAPPED):
        out.append(f'{LABEL}_s{SEED} logged {r["swapped"]} replaced layers, not {N_SWAPPED}')
    return out


def readings(pair, rows):
    p = PAIRS[pair]
    bad = problems(pair, rows)
    if bad:
        return dict(pair=pair, problems=bad, refs=None, arm=dict(H_none='not read', H_ada='not read', source='not read'))
    ada = p['ada'] if p['ada'] is not None else tuple(rows[k]['bev'] for k in ADA_ROWS)
    src_bn = p['src_bn'] if p['src_bn'] is not None else tuple(rows[k]['bev'] for k in p['src_rows'])
    refs = dict(BN_none=_mean(p['none']), BN_ada=_mean(ada), BN_source=_mean(src_bn), BN_ada_seeds=list(ada),
                BN_source_seeds=list(src_bn))
    v = rows[f'{LABEL}_s{SEED}']['bev']
    s = rows[f'src_{LABEL}_s{SEED}']['bev']
    d_none, w_none = word([v], refs['BN_none'], ARM)
    d_ada, w_ada = word([v], refs['BN_ada'], ARM)
    arm = dict(value=v, d_none=d_none, H_none=w_none, d_ada=d_ada, H_ada=w_ada, source_value=s,
               source='source flag' if s < refs['BN_source'] - SOURCE_FLOOR else 'no source flag')
    return dict(pair=pair, problems=[], refs=refs, arm=arm)


def report(pair, rows, r):
    out = [f'item 74c ({ARM}), {pair}', 'label            BEV      3D  exit  W&B       swapped']
    for label, v in rows.items():
        b = 'NA' if v['bev'] is None else f'{v["bev"]:.2f}'
        z = 'NA' if v['d3'] is None else f'{v["d3"]:.2f}'
        out.append(f'{label:14s} {b:>6s} {z:>6s} {v["rc"]:5d}  {v["wandb"]:9s} {v["swapped"]}')
    if r['problems']:
        out.append('\nNOT READ:')
        out += [f'  - {p}' for p in r['problems']]
        return '\n'.join(out)
    f, a = r['refs'], r['arm']
    out.append(f'\nreferences: BN without adaptation {f["BN_none"]:.2f}, BN + AdaBN {f["BN_ada"]:.2f}, '
               f'BN on the source {f["BN_source"]:.2f}')
    out.append(f'== {ARM} (seed {SEED}): target {a["value"]:.2f}, source {a["source_value"]:.2f} ({a["source"]})')
    out.append(f'  H_none: {a["H_none"]} (d {a["d_none"]:+.2f})')
    out.append(f'  H_ada:  {a["H_ada"]} (d {a["d_ada"]:+.2f})')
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
