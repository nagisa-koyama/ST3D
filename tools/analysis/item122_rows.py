"""Item 122 (experiments_md 20261003_05 §5 item 122): the one-GPU batch-normalized nuScenes source-only detectors on the four
other swap targets, as trained and under full AdaBN, so that Table tab:ctrladabn compares BN + AdaBN and LN in one layout
(review comment #58; this session's user, 2026-12-13: 「aとb」). Saved checkpoints are re-scored; nothing is trained.
ANALYSIS: target labels score only, the AdaBN statistics read no label, and nothing selects a method.

The machinery is item 113's (analysis/item113_rows.py): the same gap-row control twins CTL[t], the same AdaBN evaluation
(`analysis/adabn_eval.sh <cfg> <ckpt> <none|target> 1.0`, statistics from 1,000 strided frames of the eval config's
DATA_CONFIG_TAR TRAIN split) and rule A for the PandaSet rows. Only the detectors differ: item 41a's one-GPU runs
32373 / 32411 / 32434 (seeds 666 / 667 / 668, centerpoint-sourceonly-nuscenes.yaml, 1 GPU x 6, epoch 20), the layout of
item 68's LN detectors 37409 / 37411 / 37413.

Parts:
  K  procedure check: 32373 on KITTI val (centerpoint-sourceonly-nuscenes2kitti.yaml), `none` -> 35.4755 and `target` ->
     63.0041 (item 74c's checks in 37598), within 0.05.
  B  the three detectors on Pandar64, Lyft-64, Lyft-40 and PandarGT, `none` and `target` (24 evaluations).

    python3 analysis/item122_rows.py --rows B            # "tag eval_cfg job epoch stats" per row of a part
    python3 analysis/item122_rows.py --rule_a_json B     # [tag, result.pkl, device, cone] of the part's PandaSet rows
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import item113_rows as R13  # noqa: E402

TOOLS, REPO = R13.TOOLS, R13.REPO
TARGETS, TARGET_NAME, CTL, NUS = R13.TARGETS, R13.TARGET_NAME, R13.CTL, R13.NUS
BN1_JOBS = {666: 32373, 667: 32411, 668: 32434}
EPOCH = 20
KITTI_CHECK = R13.A + '/centerpoint-sourceonly-nuscenes2kitti.yaml'


def _rows():
    rows = [('K', 'bn1_kitti', 666, BN1_JOBS[666], EPOCH, KITTI_CHECK, NUS, st) for st in ('none', 'target')]
    for s in sorted(BN1_JOBS):
        for t in TARGETS:
            for st in ('none', 'target'):
                rows.append(('B', 'bn1_' + t, s, BN1_JOBS[s], EPOCH, CTL[t], NUS, st))
    return rows


ROWS = _rows()
PARTS = ['K', 'B']
RECORDED = {('K', 'bn1_kitti', 666, 'none'): (35.4755, 'log', 'item 74c, 37598 (32373 on KITTI val)'),
            ('K', 'bn1_kitti', 666, 'target'): (63.0041, 'log', 'item 74c, 37598 (32373 under full AdaBN)')}
TOL = R13.TOL


def tag(part, row, seed, job, stats):
    return 'i122_%s_%s_s%d_%d_%s' % (part, row, seed, job, 'none' if stats == 'none' else 'ada')


def result_pkl(part, row, seed, job, epoch, cfg, stats):
    """Where adabn_eval.py writes result.pkl (--extra_tag = --eval_tag = tag; output keyed by the EVAL config)."""
    t = tag(part, row, seed, job, stats)
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return REPO / 'output' / group / stem / t / 'eval' / ('epoch_%d' % epoch) / t / 'result.pkl'


def pandaset_target(part, row):
    """(device, cone) for a PandaSet row (0 = Pandar64 spin, 360 deg; 1 = PandarGT flash, in the cone), else None."""
    if row.endswith('_p64'):
        return 0, False
    if row.endswith('_pgt'):
        return 1, True
    return None


def rule_a_rows(parts):
    out = []
    for part, row, seed, job, epoch, cfg, _, stats in ROWS:
        dc = pandaset_target(part, row)
        if part in parts and dc is not None:
            out.append([tag(part, row, seed, job, stats), str(result_pkl(part, row, seed, job, epoch, cfg, stats)),
                        dc[0], dc[1]])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', choices=PARTS)
    p.add_argument('--rule_a_json', nargs='+', choices=PARTS, metavar='PART')
    args = p.parse_args()
    if args.rows:
        for part, row, seed, job, epoch, cfg, _, stats in ROWS:
            if part == args.rows:
                print(tag(part, row, seed, job, stats), cfg, job, epoch, stats)
    elif args.rule_a_json:
        print(json.dumps(rule_a_rows(args.rule_a_json), indent=1))
    else:
        p.print_help()


if __name__ == '__main__':
    main()
