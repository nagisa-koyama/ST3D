"""Item 98, a KITTI row of the x4 IA-SSD grid and the KITTI oracle O on cropped KITTI val (experiments_md 20261003_05 §5
item 98; ANALYSIS: target labels score only). Reads the jobs' error logs; host python is enough (stdlib only).

    python3 analysis/item98_kitti_row_read.py ROW ROW_JOB ORACLE_JOB [OUT_DIR]

ROW is P, L or C1 (O reads the oracle against itself). A job's value is Car AP_R40 at IoU 0.7, MODERATE, BEV and 3D (the
middle column of the KITTI block) on KITTI val cropped to the camera FOV, with the camera-FOV prediction filter, at epoch
152, the MEAN OF TWO SCORINGS (the budget step samples and pads at random), as the oracle's gate was read (38484: 79.58 /
69.63): the in-run evaluation of epoch 152 (train.py) and the re-scoring of the job's epoch-152 checkpoint tagged
i98_K_<ROW>_x4_s666_<job>_r2 (analysis/eval_checkpoint.sh with the row's own config, whose eval block is the oracle's).
Procedure checks, else PROBLEM and no value: the training log is train.py on the row's config, its DATA_CONFIG_TAR is
KittiDataset, test split val, FOV_POINTS_ONLY True and TEST.BOX_FILTER.FOV_FILTER True; the in-run epoch-152 block lies in
the training part; the re-scoring was run by test.py on the row's config and on the job's own epoch-152 checkpoint (the
job's first W&B run directory).
Printed: the row, O and O - row (BEV, 3D), each job's two scorings and their BEV difference; Pedestrian AP_R40 at IoU 0.5,
moderate, beside. No bar and no word: the Fig. 1 cells are formed from these values as for CenterPoint's grid (one seed,
descriptive until the second). Writes item98_K_<ROW>.{txt,json} into OUT_DIR.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
A = 'cfgs/da-ieee-access-analysis/item98/'
EPOCH = 152
CFGS = {'O': A + 'iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
        'P': A + 'iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
        'L': A + 'iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
        'C1': A + 'iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml'}
CAR_HDR, PED_HDR = 'Car AP_R40@0.70, 0.70, 0.70:', 'Pedestrian AP_R40@0.50, 0.50, 0.50:'
MODERATE = 1
RUN_RE = re.compile(r'Run data is saved locally in \S*run-\d{8}_\d{6}-([a-z0-9]{8})')
EVAL_VIEW = {'DATA_CONFIG_TAR.DATASET': 'KittiDataset', 'DATA_CONFIG_TAR.DATA_SPLIT.test': 'val',
             'DATA_CONFIG_TAR.FOV_POINTS_ONLY': 'True', 'DATA_CONFIG_TAR.TEST.BOX_FILTER.FOV_FILTER': 'True'}


def _ap(lines, i, hdr, stop):
    """(bev, 3d), moderate column, of the first `hdr` block at or after line i and before a line containing `stop`."""
    for k in range(i, len(lines) - 3):
        if stop and stop in lines[k] and k > i:
            return None
        if lines[k].strip().endswith(hdr):
            return (float(lines[k + 2].split(':')[-1].split(',')[MODERATE]),
                    float(lines[k + 3].split(':')[-1].split(',')[MODERATE]))
    return None


def parse(lines):
    """{'train': {...} or None, 'tags': {tag: {...}}, 'first_run': W&B id of the log's first run}."""
    # The training part ends where test.py's first argument dump starts (the re-scoring); train.py's own in-run evaluation
    # also logs through eval_utils, so the cut is at test.py's cfg_file line.
    first_test = next((i for i, l in enumerate(lines) if re.search(r'test\.py \d+ +INFO\] +cfg_file ', l)), len(lines))
    head = lines[:first_test]
    runs = [m.group(1) for m in (RUN_RE.search(l) for l in head) if m]
    out = dict(first_run=runs[0] if runs else None, train=None, tags={})

    def cfgval(key):
        for l in head:
            m = re.search(r'INFO\]\s+cfg\.%s: (\S+)\s*$' % re.escape(key), l)
            if m:
                return m.group(1)
        return None
    cfg_file = next((m.group(1) for m in (re.search(r'train\.py \d+ +INFO\] +cfg_file +(\S+)', l) for l in head) if m), None)
    perf = next((i for i, l in enumerate(head) if re.search(r'Performance of EPOCH %d\b' % EPOCH, l)), None)
    if cfg_file is not None:
        out['train'] = dict(cfg_file=cfg_file, view={k: cfgval(k) for k in EVAL_VIEW}, car=None, ped=None)
        if perf is not None:
            out['train']['car'] = _ap(head, perf, CAR_HDR, 'Performance of EPOCH')
            out['train']['ped'] = _ap(head, perf, PED_HDR, 'Performance of EPOCH')
    wid, cfg, ckpt = None, None, None
    for i in range(len(lines)):
        l = lines[i]
        m = RUN_RE.search(l)
        if m:
            wid, cfg, ckpt = m.group(1), None, None
            continue
        m = re.search(r'test\.py \d+ +INFO\] +(cfg_file|ckpt|eval_tag) +(\S+)\s*$', l)
        if not m:
            continue
        if m.group(1) == 'cfg_file':
            cfg = m.group(2)
        elif m.group(1) == 'ckpt':
            ckpt = m.group(2)
        elif m.group(2) not in out['tags']:      # the first block of a tag counts (as item97_read)
            out['tags'][m.group(2)] = dict(wandb=wid, cfg_file=cfg, ckpt=ckpt, car=_ap(lines, i, CAR_HDR, 'eval_tag'),
                                           ped=_ap(lines, i, PED_HDR, 'eval_tag'))
    return out


def value(parsed, row, job, seed=666):
    """The job's value: dict(car, ped, scorings, spread) or dict(problem=...)."""
    cfg_file = CFGS[row]
    sc, problems = [], []
    tr = parsed['train']
    if tr is None or tr['cfg_file'] != cfg_file:
        problems.append('training log of %s is not train.py on %s (%s)' % (job, cfg_file, tr and tr['cfg_file']))
    elif tr['view'] != EVAL_VIEW:
        problems.append('the in-run evaluation of %s is not cropped KITTI val with the FOV filter (%s)' % (job, tr['view']))
    elif tr['car'] is None:
        problems.append('no in-run epoch-%d Car block in %s' % (EPOCH, job))
    else:
        sc.append(dict(name='in-run', car=tr['car'], ped=tr['ped'], wandb=parsed['first_run']))
    tag = 'i98_K_%s_x4_s%s_%s_r2' % (row, seed, job)
    s = parsed['tags'].get(tag)
    if s is None or s['car'] is None:
        problems.append('scoring %s missing' % tag)
    else:
        ck = '/run-' if parsed['first_run'] is None else '-%s/' % parsed['first_run']
        if s['cfg_file'] != cfg_file or not (s['ckpt'] or '').endswith('checkpoint_epoch_%d.pth' % EPOCH) \
                or ck not in (s['ckpt'] or ''):
            problems.append('scoring %s ran on %s / %s, want %s on epoch %d of run %s' % (
                tag, s['cfg_file'], s['ckpt'], cfg_file, EPOCH, parsed['first_run']))
        else:
            sc.append(dict(name='r2', car=s['car'], ped=s['ped'], wandb=s['wandb']))
    if problems:
        return dict(problem='; '.join(problems))
    car = tuple((sc[0]['car'][m] + sc[1]['car'][m]) / 2 for m in (0, 1))
    ped = tuple((sc[0]['ped'][m] + sc[1]['ped'][m]) / 2 for m in (0, 1)) if all(x['ped'] for x in sc) else None
    return dict(car=car, ped=ped, spread=abs(sc[0]['car'][0] - sc[1]['car'][0]), scorings=sc)


def read(row_lines, oracle_lines, row, row_job, oracle_job):
    if row not in CFGS:
        raise ValueError('KITTI has no row %s (rows: %s)' % (row, ', '.join(CFGS)))
    r = value(parse(row_lines), row, row_job)
    o = value(parse(oracle_lines), 'O', oracle_job)
    out = dict(target='KITTI', row=row, row_job=row_job, oracle_job=oracle_job, row_value=r, oracle_value=o)
    if 'problem' in r or 'problem' in o:
        out['problem'] = '; '.join(x['problem'] for x in (r, o) if 'problem' in x)
    else:
        out['o_minus_row'] = (o['car'][0] - r['car'][0], o['car'][1] - r['car'][1])
    return out


def report(out):
    R = out['row']
    if 'problem' in out:
        return 'item 98 KITTI row %s: PROBLEM %s (row job %s, oracle job %s)\n' % (R, out['problem'], out['row_job'],
                                                                                 out['oracle_job'])
    L = ['item 98 KITTI row %s: x4 IA-SSD %s (seed 666) against O %s, cropped KITTI val, epoch %d, Car AP_R40 IoU 0.7 '
         'moderate, each the mean of two scorings' % (R, out['row_job'], out['oracle_job'], EPOCH)]
    for name, v in (('%s %s' % (R, out['row_job']), out['row_value']), ('O %s' % out['oracle_job'], out['oracle_value'])):
        L.append('  %-9s BEV / 3D %.2f / %.2f (%s; BEV differs by %.2f)' % (
            name, v['car'][0], v['car'][1], ', '.join('%s %.2f / %.2f W&B %s' % (s['name'], s['car'][0], s['car'][1],
                                                                                s['wandb']) for s in v['scorings']),
            v['spread']))
    L.append('  O - %s: %+.2f BEV / %+.2f 3D (one seed; no word)' % (R, out['o_minus_row'][0], out['o_minus_row'][1]))
    if out['row_value']['ped'] and out['oracle_value']['ped']:
        L.append('  beside, Pedestrian AP_R40 IoU 0.5 moderate BEV / 3D: %s %.2f / %.2f, O %.2f / %.2f' % (
            R, out['row_value']['ped'][0], out['row_value']['ped'][1], out['oracle_value']['ped'][0],
            out['oracle_value']['ped'][1]))
    return '\n'.join(L) + '\n'


def log_lines(job):
    err = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
    assert len(err) == 1, (job, err)
    return open(err[0], errors='replace').read().replace('\r', '\n').split('\n')


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    row, row_job, oracle_job = argv[1], argv[2], argv[3]
    out = read(log_lines(row_job), log_lines(oracle_job), row, row_job, oracle_job)
    text = report(out)
    print(text, end='')
    if len(argv) > 4:
        d = Path(argv[4])
        d.mkdir(parents=True, exist_ok=True)
        (d / ('item98_K_%s.txt' % row)).write_text(text)
        (d / ('item98_K_%s.json' % row)).write_text(json.dumps(out, indent=1, default=str))
    return 1 if 'problem' in out else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
