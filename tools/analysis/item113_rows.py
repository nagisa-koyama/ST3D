"""Item 113 (experiments_md 20261003_05 §5 item 113): the referees' evaluation-only requests on the detection paper (the
paper session's user, 2026-12-08: 「採点だけの指摘は対応」). Saved checkpoints are re-scored; nothing is trained. ANALYSIS:
target labels score only, the AdaBN statistics read no label, and nothing selects a method.

One row table for the launcher (scripts/_item113_evals_20261208.sh), the rule-A successor
(scripts/_item113_rulea_20261208.sh), the reader (analysis/item113_read.py), the CPU load check
(analysis/item113_load_check.py) and the tests (tests/test_item113.py). Host python, standard library only.

Parts (each separable; the first row of a part with a `none` row is its procedure check):
  K  (a, required)  KITTI intensity swap under AdaBN: O^i 37530 / 37541 / 37959 and IM 37532 / 37662 / 37960, epoch 152,
                    each scored `none` (reproduces item 72's in-run value) and `target` (full AdaBN).
  W  (a, optional)  Waymo intensity: O^i 37521 / 37663, IM 37522 / 37678, epoch 7 (2 GPUs x 3 with SyncBN in training).
  P  (a, optional)  Pandar64 intensity: O^i 37533 / 37691, IM 37709 / 37713, epoch 115; rule A, 360 deg.
  G  (a, optional)  PandarGT intensity: O^i 37841 / 37869, IM 37848 / 37877, epoch 115; rule A in the cone.
  C  (b, required)  the nuScenes source-only control 25743 (epoch 20) on Pandar64, Lyft-64, Lyft-40 and PandarGT, through
                    each target's gap-row twin, `none` (reproduces the gap row's value) and `target`.
  S  (b, optional)  the control's other seeds 31818 / 32207 on the same four targets, `none` and `target`.
  N  (b, optional)  item 68's LN source-only detectors 37409 / 37411 / 37413 on the same four targets, plain (`none`).
  T  (c, optional)  KITTI's lattice detector P_K (32283 / 32284 / 38100) on KITTI val thinned by its own RING_THIN
                    pattern, and the equal-density detector L_K (32289 / 32290 / 38102) on val thinned by its own
                    RANGE_KEEP (item 42a''s twin); no AdaBN. Checks: 25743 on item 39's p-pattern twin (45.0664) and L_K
                    666 / 667 on 42a''s twin (66.8881 / 66.1179).

AdaBN = `analysis/adabn_eval.sh <cfg> <ckpt> target 1.0`: every BatchNorm re-estimated on 1,000 strided frames of the eval
config's DATA_CONFIG_TAR TRAIN split, eval-mode view, no labels, no BEV mask and no point crop (items 42a / 100).

    python3 analysis/item113_rows.py --rows K            # "tag eval_cfg job epoch stats" per row of a part
    python3 analysis/item113_rows.py --rule_a_json C S   # [tag, result.pkl, device, cone] of the parts' PandaSet rows
"""
import argparse
import json
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
A = 'cfgs/da-ieee-access'
AA = 'cfgs/da-ieee-access-analysis'
I72 = AA + '/item72/centerpoint-item72-'
I113 = AA + '/item113/centerpoint-item113-'
S2 = AA + '/factorswap-s2/centerpoint-factorswap-s2-'

# Part K / W / P / G: the O^i config scores both rows (each IM config = it + DATA_CONFIG.TRAIN_FACTOR_SWAP, training only).
EVAL_I = {'K': I72 + 'kitti-oracle-xyzi.yaml',
          'W': A + '/centerpoint-sourceonly-waymo2waymo-xyzi.yaml',
          'P': A + '/centerpoint-pandaset-spin2spin-xyzi.yaml',
          'G': A + '/centerpoint-pandaset-flash2flash-xyzi.yaml'}
TRAIN_IM = {'K': I72 + 'kitti-imap.yaml', 'W': I72 + 'waymo-imap.yaml', 'P': I72 + 'pandaspin-imap.yaml',
            'G': AA + '/item73/centerpoint-item73-imap.yaml'}
INTENSITY_JOBS = {  # part: (epoch, {seed: (O^i job, IM job)})
    'K': (152, {666: (37530, 37532), 667: (37541, 37662), 668: (37959, 37960)}),
    'W': (7, {666: (37521, 37522), 667: (37663, 37678)}),
    'P': (115, {666: (37533, 37709), 667: (37691, 37713)}),   # 37709 = 37535 resumed from epoch 92 (same run config)
    'G': (115, {666: (37841, 37848), 667: (37869, 37877)}),
}

# Part C / S / N: the gap row's control twin per target (DATA_CONFIG_TAR = the target oracle's; Lyft at rule G heights).
TARGETS = ['p64', 'l64', 'l40', 'pgt']
TARGET_NAME = {'p64': 'Pandar64 (rule A, 360 deg)', 'l64': 'Lyft-64', 'l40': 'Lyft-40',
               'pgt': 'PandarGT (rule A in the cone)'}
CTL = {'p64': AA + '/factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-nuscenes-oracle-on-pandaset.yaml',
       'l64': AA + '/factorswap-lyft64/centerpoint-factorswap-lyft64-evalonly-nuscenes-oracle-on-lyft64.yaml',
       'l40': AA + '/factorswap-lyft40/centerpoint-factorswap-lyft40-evalonly-nuscenes-oracle-on-lyft40.yaml',
       'pgt': AA + '/item89/centerpoint-item89-evalonly-nuscenes-oracle-on-pandargt.yaml'}
TARGET_ORACLE = {'p64': A + '/centerpoint-pandaset-spin2spin.yaml',
                 'l64': AA + '/factorswap-lyft64/centerpoint-factorswap-lyft64-oracle.yaml',
                 'l40': AA + '/factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml',
                 'pgt': A + '/centerpoint-pandaset-flash2flash.yaml'}
LN_TWIN = {'p64': I113 + 'ln-on-pandar64.yaml', 'l64': I113 + 'ln-on-lyft64.yaml', 'l40': I113 + 'ln-on-lyft40.yaml',
           'pgt': I113 + 'ln-on-pandargt.yaml'}
NUS = A + '/centerpoint-sourceonly-nuscenes.yaml'
NUS_LN = AA + '/item68/centerpoint-item68-nuscenes-ln.yaml'
CONTROL_JOBS = {666: 25743, 667: 31818, 668: 32207}
LN_JOBS = {666: 37409, 667: 37411, 668: 37413}

# Part T.
KITTI_ORACLE = A + '/centerpoint-sourceonly-kitti2kitti-noros-zshift.yaml'
P_K, L_K = S2 + 'p-pattern.yaml', S2 + 'l-latcount.yaml'
TWIN_P = I113 + 'kitti-eval-p-pattern.yaml'
TWIN_L = AA + '/item42/centerpoint-factorswap-s2-eval-l-latcount.yaml'   # 42a''s twin, unchanged
TWIN_CTL_P = AA + '/item39/centerpoint-control-eval-p-pattern.yaml'      # item 39 B2 (c), unchanged
P_K_JOBS = {666: 32283, 667: 32284, 668: 38100}
L_K_JOBS = {666: 32289, 667: 32290, 668: 38102}


def _rows():
    rows = []  # part, row, seed, job, epoch, eval cfg, training cfg, stats
    for part, (ep, jobs) in INTENSITY_JOBS.items():
        ev = EVAL_I[part]
        nones = [666] if part != 'K' else [666, 667, 668]   # KITTI: every checkpoint is checked as trained
        for s in nones:
            rows.append((part, 'Oi', s, jobs[s][0], ep, ev, ev, 'none'))
            if part == 'K':
                rows.append((part, 'IM', s, jobs[s][1], ep, ev, TRAIN_IM[part], 'none'))
        for s in sorted(jobs):
            rows.append((part, 'Oi', s, jobs[s][0], ep, ev, ev, 'target'))
            rows.append((part, 'IM', s, jobs[s][1], ep, ev, TRAIN_IM[part], 'target'))
    for t in TARGETS:
        for st in ('none', 'target'):
            rows.append(('C', 'ctl_' + t, 666, CONTROL_JOBS[666], 20, CTL[t], NUS, st))
    for s in (667, 668):
        for t in TARGETS:
            for st in ('none', 'target'):
                rows.append(('S', 'ctl_' + t, s, CONTROL_JOBS[s], 20, CTL[t], NUS, st))
    for s in sorted(LN_JOBS):
        for t in TARGETS:
            rows.append(('N', 'ln_' + t, s, LN_JOBS[s], 20, LN_TWIN[t], NUS_LN, 'none'))
    rows += [('T', 'ctlP', 666, 25743, 20, TWIN_CTL_P, NUS, 'none'),
             ('T', 'L', 666, L_K_JOBS[666], 152, TWIN_L, L_K, 'none'),
             ('T', 'L', 667, L_K_JOBS[667], 152, TWIN_L, L_K, 'none'),
             ('T', 'L', 668, L_K_JOBS[668], 152, TWIN_L, L_K, 'none')]
    rows += [('T', 'P', s, P_K_JOBS[s], 152, TWIN_P, P_K, 'none') for s in sorted(P_K_JOBS)]
    return rows


ROWS = _rows()
PARTS = ['K', 'W', 'P', 'G', 'C', 'S', 'N', 'T']
REQUIRED = ['K', 'C']

# Procedure checks: (part, row, seed, stats) -> (value on record, metric, source). Car BEV AP_R40 at IoU 0.7 unless the
# metric says otherwise; 'log' = the evaluation's own KITTI-metric block (KITTI: moderate), 'ruleA' = the CPU successor.
RECORDED = {
    ('K', 'Oi', 666, 'none'): (81.1045, 'log', 'item 72, 37530 in-run'),
    ('K', 'IM', 666, 'none'): (74.3794, 'log', 'item 72, 37532 in-run'),
    ('K', 'Oi', 667, 'none'): (80.1530, 'log', 'item 72, 37541 in-run'),
    ('K', 'IM', 667, 'none'): (61.1094, 'log', 'item 72, 37662 in-run'),
    ('K', 'Oi', 668, 'none'): (80.8311, 'log', 'item 72, 37959 in-run'),
    ('K', 'IM', 668, 'none'): (58.1012, 'log', 'item 72, 37960 in-run'),
    ('W', 'Oi', 666, 'none'): (66.5484, 'log', 'item 72, 37521 in-run'),
    ('P', 'Oi', 666, 'none'): (83.64, 'ruleA', 'item 72, rule A of 37533'),
    ('G', 'Oi', 666, 'none'): (81.98, 'ruleA', 'item 73, rule A of 37841 (cone)'),
    ('C', 'ctl_p64', 666, 'none'): (7.2801, 'ruleA', 'item 34 E1 31983 / 31984'),
    ('C', 'ctl_l64', 666, 'none'): (8.8222, 'log', 'item 34 E2 31985'),
    ('C', 'ctl_l40', 666, 'none'): (12.2349, 'log', 'item 34 E2 31985'),
    ('C', 'ctl_pgt', 666, 'none'): (0.0356, 'ruleA', 'item 89, 38066 (cone)'),
    ('T', 'ctlP', 666, 'none'): (45.0664, 'log', 'item 39 B2 (c), 32329'),
    ('T', 'L', 666, 'none'): (66.8881, 'log', "item 42a', 32383"),
    ('T', 'L', 667, 'none'): (66.1179, 'log', "item 42a', 32383"),
}
# PandarGT's control scores near 0, so its check also needs the as-scored Car R40 bbox AP of 38066's log (12.4904).
RECORDED_BBOX = {('C', 'ctl_pgt', 666, 'none'): 12.4904}
TOL = 0.05


def tag(part, row, seed, job, stats):
    return 'i113_%s_%s_s%d_%d_%s' % (part, row, seed, job, 'none' if stats == 'none' else 'ada')


def result_pkl(part, row, seed, job, epoch, cfg, stats):
    """Where adabn_eval.py writes result.pkl (--extra_tag = --eval_tag = tag; output keyed by the EVAL config)."""
    t = tag(part, row, seed, job, stats)
    group, stem = '/'.join(cfg.split('/')[1:-1]), Path(cfg).stem
    return REPO / 'output' / group / stem / t / 'eval' / ('epoch_%d' % epoch) / t / 'result.pkl'


def pandaset_target(part, row):
    """(device, cone) for a PandaSet row (device 0 = Pandar64 spin, 1 = PandarGT flash), else None."""
    if part == 'P' or row.endswith('_p64'):
        return 0, False
    if part == 'G' or row.endswith('_pgt'):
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
