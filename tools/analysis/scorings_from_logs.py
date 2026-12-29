"""Every KITTI-metric scoring a job printed, Car and Pedestrian side by side (ANALYSIS; experiments_md 20261003_05 §5
item 153, the paper session's pedestrian request of 2026-12-24). Read-only: logs only.

    python analysis/scorings_from_logs.py <out.csv> <job> [<job> ...]

For each job, the logs tools/logs/{output,error}_<job>_*.txt are read (carriage returns as newlines) and every block that
starts at "Performance of EPOCH <x>" is parsed: Car AP_R40 at (0.70, 0.70, 0.70) BEV / 3D and Pedestrian AP_R40 at
(0.50, 0.50, 0.50) BEV / 3D, moderate column (the second; a non-KITTI target prints three equal columns), and Cyclist at
(0.50, 0.50, 0.50) BEV for reference. One CSV row per block, numbered in log order, with the epoch label, the config
(`cfg_file`), the checkpoint (`ckpt` / `pretrained_model` lines), the log file, and the scoring script's stdout header
(`=== <name> (train job, epoch, stats, cfg) ===`) when there is one header per block. A block printed twice (stdout and
stderr) is kept once.
"""
import csv
import glob
import re
import sys

LOGS = '/home/koyama/code/ST3D/tools/logs'
FIELDS = ['job', 'wandb', 'block', 'label', 'epoch', 'car_bev', 'car_3d', 'ped_bev', 'ped_3d', 'cyc_bev', 'cfg_file', 'ckpt', 'log']
SKIP_HEADER = re.compile(r'done|failures|code frozen|scoring seed|^=== *$', re.I)


def moderate(line):
    v = [x.strip() for x in line.split(',')]
    return v[1] if len(v) > 1 else v[0]


def parse_block(blk):
    out = {}
    for key, cls, thr in (('car', 'Car', r'0\.70, 0\.70, 0\.70'), ('ped', 'Pedestrian', r'0\.50, 0\.50, 0\.50'),
                          ('cyc', 'Cyclist', r'0\.50, 0\.50, 0\.50')):
        m = re.search(r'^%s AP_R40@%s:\s*\n.*\n\s*bev\s+AP:([^\n]+)\n\s*3d\s+AP:([^\n]+)' % (cls, thr), blk, re.M)
        out[key + '_bev'] = moderate(m.group(1)) if m else ''
        out[key + '_3d'] = moderate(m.group(2)) if m else ''
    return out


WANDB = re.compile(r'Run data is saved locally in \S*run-\d{8}_\d{6}-(\w+)')


def blocks(text):
    starts = [(m.start(), m.group(1)) for m in re.finditer(r'Performance of EPOCH\s*(\S+)', text)]
    for k, (s, ep) in enumerate(starts):
        e = starts[k + 1][0] if k + 1 < len(starts) else len(text)
        yield ep, text[s:e]


def wandb_before(text, pos):
    """The W&B run whose 'Run data is saved locally' line comes last before `pos` (a job that scores several
    checkpoints opens one W&B run per scoring)."""
    ids = [m.group(1) for m in WANDB.finditer(text, 0, pos)]
    return ids[-1] if ids else ''


def first(pat, text):
    m = re.search(pat, text, re.M)
    return m.group(1).strip() if m else ''


def headers(job):
    """The scoring scripts' '=== <name> (train job ..., epoch ..., stats ..., <cfg>) ===' lines on stdout, in order."""
    out = []
    for f in sorted(glob.glob('%s/output_%s_*.txt' % (LOGS, job))):
        for line in open(f, errors='replace').read().replace('\r', '\n').split('\n'):
            line = line.strip()
            if line.startswith('===') and line.endswith('===') and not SKIP_HEADER.search(line):
                out.append(line.strip('= ').strip())
    return out


def job_rows(job):
    """`job` is a Slurm job id (its tools/logs files) or the path of one log file (a scoring script's own per-scoring
    log, e.g. /home/koyama/data/item84/p2n_ada_26533.log; the file name is then the job column)."""
    rows, seen = [], set()
    files = [job] if '/' in job else sorted(glob.glob('%s/output_%s_*.txt' % (LOGS, job)) +
                                            glob.glob('%s/error_%s_*.txt' % (LOGS, job)))
    for f in files:
        text = open(f, errors='replace').read().replace('\r', '\n')
        cfg = first(r'INFO\]\s+cfg_file\s+(\S+)', text)
        ckpt = first(r'INFO\]\s+ckpt\s+(\S+)', text) or first(r'INFO\]\s+pretrained_model\s+(\S+)', text)
        wb = first(r'Run data is saved locally in \S*run-\d{8}_\d{6}-(\w+)', text)
        for ep, blk in blocks(text):
            p = parse_block(blk)
            wb_blk = wandb_before(text, text.find(blk)) or wb
            key = (ep, p['car_bev'], p['car_3d'], p['ped_bev'], p['ped_3d'])
            if key in seen or not p['car_bev']:
                continue
            seen.add(key)
            rows.append(dict(job=job, wandb=wb_blk, block=len(rows), epoch=ep, cfg_file=cfg, ckpt=ckpt, log=f.split('/')[-1], **p))
    # A scoring script prints one header per scoring on stdout and the blocks on stderr: pair them by order only when the
    # counts agree (otherwise the label stays empty and the block is matched by its Car value).
    h = headers(job) if '/' not in job else []
    if len(h) == len(rows):
        for r, lab in zip(rows, h):
            r['label'] = lab
    return rows


def main():
    out, jobs = sys.argv[1], sys.argv[2:]
    rows = [r for j in jobs for r in (job_rows(j) or [dict(job=j, block='', epoch='NO BLOCK')])]
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('%d jobs, %d blocks -> %s' % (len(jobs), len(rows), out))


if __name__ == '__main__':
    main()
