"""Item 131 D2: score every epoch of a self-training row on its target val, and collect Car AP_R40.

ANALYSIS (experiments_md T05 item 131). Target labels score the checkpoints, to size what picking the
best epoch on target labels (the official ST3D++ instructions) adds over the final epoch. Nothing
here chooses or feeds a method setting.

    plan    --runs ID[,ID] [--first 1 --last 30]
            print "<epoch>\t<host checkpoint path>"; a later run id overrides an earlier one (a resumed row)
    collect --logdir DIR --plan PLAN --out TSV [--inrun LOG[,LOG]]
            parse DIR/eNN.log (one eval_checkpoint.sh scoring each), write one line per epoch, print the
            summary; with --inrun, compare the epochs the training run scored itself

Stdlib only (runs on the host or in the container).
"""
import argparse
import glob
import os
import re
import statistics
import sys

WANDB = '/home/koyama/data/wandb'
HDR_07 = 'Car AP_R40@0.70, 0.70, 0.70:'
HDR_05 = 'Car AP_R40@0.70, 0.50, 0.50:'
_AP = re.compile(r'^(bbox|bev|3d|aos)\s+AP:\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*$')
_LOAD = re.compile(r'Loading parameters from checkpoint (\S+?checkpoint_epoch_(\d+)\.pth)')
_WANDB_RUN = re.compile(r'wandb\.ai/nagisa/[^/\s]+/runs/([a-z0-9]+)')


def ckpt_plan(run_ids, epochs, base=WANDB):
    """[(epoch, path)] over `epochs`; a later run id overrides an earlier one at a shared epoch."""
    found = {}
    for rid in run_ids:
        dirs = glob.glob(os.path.join(base, 'run-*-%s' % rid, 'files', 'ckpt'))
        if len(dirs) != 1:
            raise FileNotFoundError('%s: %d checkpoint dirs under %s' % (rid, len(dirs), base))
        for p in glob.glob(os.path.join(dirs[0], 'checkpoint_epoch_*.pth')):
            m = re.search(r'checkpoint_epoch_(\d+)\.pth$', p)
            if m:
                found[int(m.group(1))] = p
    missing = [e for e in epochs if e not in found]
    if missing:
        raise FileNotFoundError('missing epochs %s' % missing)
    return [(e, found[e]) for e in epochs]


def _ap_lines(lines, start, n=5):
    """bev / 3d triples (easy, moderate, hard) from the n lines after a block header."""
    out = {}
    for ln in lines[start + 1:start + 1 + n]:
        m = _AP.match(ln.strip())
        if m and m.group(1) in ('bev', '3d'):
            out[m.group(1)] = tuple(float(m.group(k)) for k in (2, 3, 4))
    return out


def parse_scored(text):
    """[(checkpoint epoch or None, block)] for every Car AP_R40 IoU-0.7 block, in order.

    block = {'bev': (e, m, h), '3d': ..., 'bev05': ..., '3d05': ...}; the epoch is that of the latest
    'Loading parameters from checkpoint' line before the block (a pretrained load followed by training
    and then an evaluation load is overridden by the evaluation load).
    """
    lines = text.splitlines()
    out, epoch = [], None
    for i, ln in enumerate(lines):
        m = _LOAD.search(ln)
        if m:
            epoch = int(m.group(2))
            continue
        if ln.strip() != HDR_07:
            continue
        blk = _ap_lines(lines, i)
        if set(blk) != {'bev', '3d'}:
            raise ValueError('incomplete Car R40 block at line %d' % (i + 1))
        for j in range(i + 1, min(i + 12, len(lines))):
            if lines[j].strip() == HDR_05:
                b5 = _ap_lines(lines, j)
                if set(b5) != {'bev', '3d'}:
                    raise ValueError('incomplete Car R40 IoU-0.5 block at line %d' % (j + 1))
                blk['bev05'], blk['3d05'] = b5['bev'], b5['3d']
                break
        else:
            raise ValueError('no IoU-0.5 block after line %d' % (i + 1))
        out.append((epoch, blk))
    return out


def summarize(rows):
    """rows: [(epoch, bev_mod, 3d_mod)] in epoch order. Best = highest value, earliest epoch on ties."""
    final = rows[-1]
    best_bev = max(rows, key=lambda r: (r[1], -r[0]))
    best_3d = max(rows, key=lambda r: (r[2], -r[0]))
    last5 = [r[1] for r in rows[-5:]]
    return {
        'final_epoch': final[0], 'final_bev': final[1], 'final_3d': final[2],
        'best_bev_epoch': best_bev[0], 'best_bev': best_bev[1], 'best_bev_minus_final': best_bev[1] - final[1],
        'best_3d_epoch': best_3d[0], 'best_3d': best_3d[2], 'best_3d_minus_final': best_3d[2] - final[2],
        'last5_bev_mean': statistics.mean(last5),
        'last5_bev_sd': statistics.stdev(last5) if len(last5) > 1 else 0.0,
        'last5_bev_range': max(last5) - min(last5),
    }


def collect(logdir, plan_rows, inrun_logs=()):
    """Return (tsv lines, problems, summary, in-run comparisons)."""
    problems, table = [], []
    head = ('epoch\tckpt_epoch\tbev_easy\tbev_mod\tbev_hard\t3d_easy\t3d_mod\t3d_hard\t'
            'bev05_mod\t3d05_mod\twandb')
    lines = [head]
    for ep, _ in plan_rows:
        path = os.path.join(logdir, 'e%02d.log' % ep)
        if not os.path.exists(path):
            problems.append('epoch %d: no log' % ep)
            continue
        text = open(path, errors='replace').read()
        if 'Traceback' in text:
            problems.append('epoch %d: Traceback in log' % ep)
        try:
            scored = parse_scored(text)
        except ValueError as e:
            problems.append('epoch %d: %s' % (ep, e))
            continue
        if not scored:
            problems.append('epoch %d: no Car R40 block' % ep)
            continue
        ck, b = scored[-1]
        if ck != ep:
            problems.append('epoch %d: log scored checkpoint epoch %s' % (ep, ck))
            continue
        runs = _WANDB_RUN.findall(text)
        lines.append('\t'.join([str(ep), str(ck)] + ['%.4f' % v for v in b['bev'] + b['3d']]
                               + ['%.4f' % b['bev05'][1], '%.4f' % b['3d05'][1], runs[-1] if runs else '-']))
        table.append((ep, b['bev'][1], b['3d'][1]))
    summary = summarize(table) if table else None
    comps = []
    if inrun_logs:
        mine = {ep: (bev, d3) for ep, bev, d3 in table}
        for lg in inrun_logs:
            for ck, b in parse_scored(open(lg, errors='replace').read()):
                if ck in mine:
                    comps.append((ck, os.path.basename(lg), b['bev'][1], mine[ck][0],
                                  b['3d'][1], mine[ck][1]))
    return lines, problems, summary, comps


def _epochs(a, b):
    return list(range(a, b + 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--runs', required=True)
    p.add_argument('--first', type=int, default=1)
    p.add_argument('--last', type=int, default=30)
    p.add_argument('--base', default=WANDB)
    c = sub.add_parser('collect')
    c.add_argument('--logdir', required=True)
    c.add_argument('--plan', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--inrun', default='')
    a = ap.parse_args(argv)
    if a.cmd == 'plan':
        for ep, path in ckpt_plan(a.runs.split(','), _epochs(a.first, a.last), a.base):
            print('%d\t%s' % (ep, path))
        return 0
    plan_rows = []
    for ln in open(a.plan):
        if ln.strip():
            ep, path = ln.rstrip('\n').split('\t')
            plan_rows.append((int(ep), path))
    inrun = [x for x in a.inrun.split(',') if x]
    lines, problems, summary, comps = collect(a.logdir, plan_rows, inrun)
    with open(a.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('scored epochs: %d of %d' % (len(lines) - 1, len(plan_rows)))
    for pr in problems:
        print('PROBLEM ' + pr)
    if summary:
        for k, v in summary.items():
            print('%s\t%s' % (k, ('%.4f' % v) if isinstance(v, float) else v))
    for ck, lg, ib, rb, i3, r3 in comps:
        print('inrun epoch %d (%s): BEV %.4f / rescore %.4f (diff %+.4f); 3D %.4f / %.4f (diff %+.4f)'
              % (ck, lg, ib, rb, rb - ib, i3, r3, r3 - i3))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
