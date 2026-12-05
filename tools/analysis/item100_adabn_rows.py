"""Item 100 (experiments_md 20261003_05 §5 item 100): the three AdaBN cells of tab:latden never measured, scored as item 42a
scored the other targets. Lyft-64 density under AdaBN (O, C1) and PandarGT lattice and density under AdaBN (O, P, L, C1),
seeds 666 / 667, full AdaBN with statistics from 1,000 strided frames of the target's UNPERTURBED TRAIN split
(`analysis/adabn_eval.sh <cfg> <ckpt> target 1.0`). ANALYSIS: target labels score only.

    python analysis/item100_adabn_rows.py --rows Y|G      # "tag eval_cfg job epoch stats" per row of part Y (Lyft-64) / G (PandarGT)
    python analysis/item100_adabn_rows.py --rule_a_json   # rows JSON of the PandarGT results (pandaset_eval_protocols.py, cone)

The first row of each part is the procedure check: O seed 666 with `--stats none` through the same evaluation path, which
must reproduce the value on record (Lyft-64 62.34, all objects; PandarGT 81.75, rule A in the cone) within 0.05.
Tests: tests/test_item100_adabn_rows.py.
"""
import argparse
import json
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
_F64 = 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-'
_I73 = 'cfgs/da-ieee-access-analysis/item73/centerpoint-item73-'
EVAL = {'Y': _F64 + 'oracle.yaml', 'G': 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml'}
ORACLE_TRAIN_G = 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml'
RECORDED_O_666 = {'Y': 62.34, 'G': 81.75}
# part, row, seed, training job, final epoch, training config, stats ('none' = the procedure check)
ROWS = [
    ('Y', 'O', 666, 31976, 30, _F64 + 'oracle.yaml', 'none'),
    ('Y', 'O', 666, 31976, 30, _F64 + 'oracle.yaml', 'target'),
    ('Y', 'O', 667, 32126, 30, _F64 + 'oracle.yaml', 'target'),
    ('Y', 'C1', 666, 31977, 30, _F64 + 'd-density.yaml', 'target'),
    ('Y', 'C1', 667, 32350, 30, _F64 + 'd-density.yaml', 'target'),
    ('G', 'O', 666, 29328, 115, ORACLE_TRAIN_G, 'none'),
    ('G', 'O', 666, 29328, 115, ORACLE_TRAIN_G, 'target'),
    ('G', 'O', 667, 29603, 115, ORACLE_TRAIN_G, 'target'),
    ('G', 'P', 666, 37743, 115, _I73 + 'p-lattice.yaml', 'target'),
    ('G', 'P', 667, 37857, 115, _I73 + 'p-lattice.yaml', 'target'),
    ('G', 'L', 666, 37748, 115, _I73 + 'l-latcount.yaml', 'target'),
    ('G', 'L', 667, 37861, 115, _I73 + 'l-latcount.yaml', 'target'),
    ('G', 'C1', 666, 37723, 115, _I73 + 'c1-density.yaml', 'target'),
    ('G', 'C1', 667, 37855, 115, _I73 + 'c1-density.yaml', 'target'),
]


def tag(part, row, seed, job, stats):
    return 'i100_%s_%s_s%d_%d%s' % (part, row, seed, job, '_none' if stats == 'none' else '')


def result_pkl(part, row, seed, job, epoch, stats):
    """Where adabn_eval.py writes result.pkl (--extra_tag = --eval_tag = tag; output keyed by the EVAL config)."""
    cfg, t = EVAL[part], tag(part, row, seed, job, stats)
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return REPO / 'output' / group / stem / t / 'eval' / ('epoch_%d' % epoch) / t / 'result.pkl'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', choices=['Y', 'G'])
    p.add_argument('--rule_a_json', action='store_true')
    args = p.parse_args()
    if args.rows:
        for part, row, seed, job, epoch, _, stats in ROWS:
            if part == args.rows:
                print(tag(part, row, seed, job, stats), EVAL[part], job, epoch, stats)
    elif args.rule_a_json:  # [label, result.pkl, device 1 = flash (PandarGT), cone True] as pandaset_eval_protocols.py reads
        print(json.dumps([['G %s s%d (job %d)%s' % (row, seed, job, ' none' if stats == 'none' else ''),
                           str(result_pkl(part, row, seed, job, epoch, stats)), 1, True]
                          for part, row, seed, job, epoch, _, stats in ROWS if part == 'G'], indent=1))
    else:
        p.print_help()


if __name__ == '__main__':
    main()
