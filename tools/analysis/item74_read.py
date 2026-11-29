"""Item 74a (experiments_md 20261003_05 §5 item 74, design fixed 2026-11-29 10:31 JST, before any number): item 68's LN / GN
checkpoints on nuScenes -> Waymo against item 41a's BN checkpoints, without and with AdaBN. UDA-LEGAL rows; Waymo val
labels are read for evaluation only.

    python3 analysis/item74_read.py SUMMARY.txt [READINGS.json]

SUMMARY.txt has one line per evaluation, "label bev 3d exit wandb swapped", written by scripts/_item74_n2w_20261129.sh.
Labels: pc_ctrl25743 (the procedure check), LN_s<seed>, GN_s<seed>, BN_none_s<seed>, BN_ada_s<seed>.
Readings (item 68's words and thresholds, through item68_norm_swap.word): per arm v, d = mean(v) - mean(reference),
H_v,none against BN without adaptation and H_v,ada against BN + AdaBN, the references being these BN rows' three-seed
means. Nothing is read unless the procedure check reproduces 27178's logged 2.2001 within 0.05, every row is scored, and
every LN / GN row logged 34 replaced BatchNorm layers. Tests: tests/test_item74_read.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item68_norm_swap import ARMS, SEEDS, word  # noqa: E402

PC_LABEL, PC_LOGGED, PC_TOL = 'pc_ctrl25743', 2.2001, 0.05
REFS = ('BN_none', 'BN_ada')
N_SWAPPED = 34


def _num(x):
    return None if x == 'NA' else float(x)


def parse(lines):
    rows = {}
    for line in lines:
        f = line.split()
        if not f or f[0].startswith('#'):
            continue
        if len(f) < 6:
            raise ValueError(f'malformed summary line: {line!r}')
        label, bev, d3, rc, wandb, swapped = f[:6]
        rows[label] = dict(bev=_num(bev), d3=_num(d3), rc=int(rc), wandb=wandb, swapped=swapped)
    return rows


def problems(rows):
    out = []
    pc = rows.get(PC_LABEL)
    if pc is None or pc['bev'] is None:
        out.append('procedure check not scored')
    elif abs(pc['bev'] - PC_LOGGED) > PC_TOL:
        out.append(f'procedure check {pc["bev"]:.4f} against the logged {PC_LOGGED} (tolerance {PC_TOL})')
    for name in ARMS + REFS:
        for s in SEEDS:
            r = rows.get(f'{name}_s{s}')
            if r is None or r['bev'] is None:
                out.append(f'{name}_s{s} not scored')
            elif name in ARMS and r['swapped'] != str(N_SWAPPED):
                out.append(f'{name}_s{s} logged {r["swapped"]} replaced layers, not {N_SWAPPED}')
    return out


def readings(rows):
    bad = problems(rows)
    if bad:
        return dict(problems=bad, refs=None, arms={a: dict(H_none='not read', H_ada='not read') for a in ARMS})
    refs = {k: sum(rows[f'{k}_s{s}']['bev'] for s in SEEDS) / len(SEEDS) for k in REFS}
    arms = {}
    for a in ARMS:
        vals = [rows[f'{a}_s{s}']['bev'] for s in SEEDS]
        d_none, w_none = word(vals, refs['BN_none'], a)
        d_ada, w_ada = word(vals, refs['BN_ada'], a)
        arms[a] = dict(vals=vals, mean=sum(vals) / len(vals), d_none=d_none, H_none=w_none, d_ada=d_ada, H_ada=w_ada)
    return dict(problems=[], refs=refs, arms=arms)


def report(rows, r):
    out = ['label            BEV      3D  exit  W&B       swapped']
    for label, v in rows.items():
        b = 'NA' if v['bev'] is None else f'{v["bev"]:.2f}'
        z = 'NA' if v['d3'] is None else f'{v["d3"]:.2f}'
        out.append(f'{label:14s} {b:>6s} {z:>6s} {v["rc"]:5d}  {v["wandb"]:9s} {v["swapped"]}')
    if r['problems']:
        out.append('\nNOT READ:')
        out += [f'  - {p}' for p in r['problems']]
        return '\n'.join(out)
    out.append(f'\nreferences: BN without adaptation {r["refs"]["BN_none"]:.2f}, BN + AdaBN {r["refs"]["BN_ada"]:.2f}')
    for a, v in r['arms'].items():
        out.append(f'== {a}: Waymo val {" / ".join(f"{x:.2f}" for x in v["vals"])} (mean {v["mean"]:.2f})')
        out.append(f'  H_none: {v["H_none"]} (d {v["d_none"]:+.2f})')
        out.append(f'  H_ada:  {v["H_ada"]} (d {v["d_ada"]:+.2f})')
    return '\n'.join(out)


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    rows = parse(Path(argv[1]).read_text().splitlines())
    r = readings(rows)
    print(report(rows, r))
    if len(argv) == 3:
        Path(argv[2]).write_text(json.dumps(dict(rows=rows, **r), indent=1))
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
