"""Car IoU 0.5 audit of the manuscript's tables (paper session's request 2026-12-05; experiments_md T05 §5 item 99; ANALYSIS:
target labels score only, nothing is selected). Host python, logs only.

    python3 analysis/iou05_audit.py JOB [JOB ...]

For every evaluation block of a job's error log (training runs: the in-run evaluations, labelled by the `epoch_N/val` line
that follows each block; eval-only runs: the `eval_tag` printed before it), prints Car AP_R40 BEV and 3D at IoU 0.7 (the
"Car AP_R40@0.70, 0.70, 0.70" block) and at IoU 0.5 (the "Car AP_R40@0.70, 0.50, 0.50" block: bbox 0.7, BEV 0.5, 3D 0.5),
all three columns (easy / moderate / hard; equal on non-KITTI targets, where the metric fabricates 2D boxes).
A printed manuscript value is matched to one block and column at IoU 0.7; its IoU 0.5 value is read from the same block
and column.
"""
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
H07 = 'Car AP_R40@0.70, 0.70, 0.70:'
H05 = 'Car AP_R40@0.70, 0.50, 0.50:'


def _cols(line):
    return tuple(float(x) for x in line.split(':', 1)[1].split(','))


def blocks(lines):
    """[{'label': str, 'wandb': id, 'c07': (bev cols, 3d cols), 'c05': (bev cols, 3d cols)}] in log order."""
    out, cur, tag, wid = [], None, None, None
    for i, l in enumerate(lines):
        m = re.search(r'Run data is saved locally in \S*run-\d{8}_\d{6}-([a-z0-9]{8})', l)
        if m:
            wid = m.group(1)
        m = re.search(r'test\.py \d+ +INFO\] +eval_tag +(\S+)\s*$', l)
        if m:
            tag = m.group(1)
        s = l.strip()
        if s == H07 and i + 3 < len(lines):
            if cur is not None and 'label' not in cur:      # a block never closed by an epoch line
                cur['label'] = tag or '?'
                out.append(cur)
            cur = {'wandb': wid, 'c07': (_cols(lines[i + 2]), _cols(lines[i + 3]))}
        elif s == H05 and cur is not None and 'c05' not in cur and i + 3 < len(lines):
            cur['c05'] = (_cols(lines[i + 2]), _cols(lines[i + 3]))
        m = re.search(r'Result is save to \S*/(epoch_\d+|no_number)/', l)
        if m and cur is not None and 'label' not in cur:
            cur['label'] = (tag + ':' if tag else '') + m.group(1)
            out.append(cur)
            cur = None
    if cur is not None and 'label' not in cur:
        cur['label'] = tag or '?'
        out.append(cur)
    return out


def read_job(job):
    errs = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
    if len(errs) != 1:
        return None, errs
    return blocks(open(errs[0], errors='replace').read().replace('\r', '\n').split('\n')), errs[0]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    for job in argv[1:]:
        B, f = read_job(job)
        if B is None:
            print('%s: log not found or ambiguous %s' % (job, f))
            continue
        print('%s (%s): %d block(s)' % (job, Path(f).name, len(B)))
        for b in B:
            c05 = b.get('c05')
            print('  %-40s W&B %s  IoU0.7 BEV %s 3D %s | IoU0.5 BEV %s 3D %s' % (
                b['label'][-40:], b['wandb'], '/'.join('%.2f' % x for x in b['c07'][0]),
                '/'.join('%.2f' % x for x in b['c07'][1]),
                '/'.join('%.2f' % x for x in c05[0]) if c05 else '-', '/'.join('%.2f' % x for x in c05[1]) if c05 else '-'))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
