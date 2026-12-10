"""Item 98, a Lyft row of the x4 IA-SSD grid and its oracle O on the target's val (experiments_md 20261003_05 §5 item 98;
ANALYSIS: target labels score only). Reads the jobs' error logs; host python is enough (stdlib only).

    python3 analysis/item98_lyft_row_read.py TARGET ROW ROW_JOB ORACLE_JOB [OUT_DIR]

TARGET is L64 (row C1) or L40 (rows P, L, C1). A job's value is Car AP_R40 at IoU 0.7, BEV and 3D (KITTI metric, all objects:
the three columns are equal, the first is taken) on the target's val at epoch 30, the MEAN OF TWO SCORINGS (the budget step
samples and pads at random):
- the oracle O (both targets) and Lyft-64 C1, whose training configs evaluate on the target's val: the in-run evaluation of
  epoch 30 (train.py) and the re-scoring tagged i98_<T>_<ROW>_x4_s666_<job>_r2, as the gates of 38489 / 38490 are read;
- Lyft-40 P / L / C1, whose in-run evaluation is on nuScenes (not read here): the two scorings tagged ..._r1 and ..._r2
  (scripts/_item98_lyft40_scorings_20261207.sh, eval config item98/iassd-x4-pb-evalonly-on-lyft40.yaml).
Procedure checks, else PROBLEM and no value: every scoring is present; an in-run value comes from a train.py log of the
expected config whose DATA_CONFIG_TAR is LyftDataset, LIDAR_CONFIG 40 / 64, test split val; each re-scoring was run by test.py
on the expected config and on the job's own epoch-30 checkpoint (the job's first W&B run directory).
Printed: the row, O and O - row (BEV, 3D), each job's two scorings and their BEV difference; Pedestrian AP_R40 at IoU 0.5
beside. No bar and no word: the Fig. 1 cells are formed from these values as for CenterPoint's grid (one seed,
descriptive until the second). Writes item98_<T>_<ROW>.{txt,json} into OUT_DIR.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
A = 'cfgs/da-ieee-access-analysis/item98/'
EPOCH = 30
TARGETS = {'L64': dict(lidar=64, oracle_cfg=A + 'iassd-x4-oracle-pb-lyft64.yaml',
                       rows={'C1': A + 'iassd-x4-global-recount-pb-lyft64.yaml'}),
           'L40': dict(lidar=40, oracle_cfg=A + 'iassd-x4-oracle-pb-lyft40.yaml',
                       rows={'P': A + 'iassd-x4-ringpattern-pb-lyft40-lyft2nuscenes.yaml',
                             'L': A + 'iassd-x4-latcount-pb-lyft40-lyft2nuscenes.yaml',
                             'C1': A + 'iassd-x4-global-recount-pb-lyft40-lyft2nuscenes.yaml'})}
EVAL_L40 = A + 'iassd-x4-pb-evalonly-on-lyft40.yaml'
CAR_HDR, PED_HDR = 'Car AP_R40@0.70, 0.70, 0.70:', 'Pedestrian AP_R40@0.50, 0.50, 0.50:'
RUN_RE = re.compile(r'Run data is saved locally in \S*run-\d{8}_\d{6}-([a-z0-9]{8})')


def plan(target, row):
    """(how, training config, re-scoring config) for each of the row and O: how = 'inrun+r2' or 'r1+r2'."""
    t = TARGETS[target]
    if row not in t['rows']:
        raise ValueError('%s has no row %s (rows: %s)' % (target, row, ', '.join(t['rows'])))
    o = ('inrun+r2', t['oracle_cfg'], t['oracle_cfg'])
    if target == 'L64':
        return ('inrun+r2', t['rows'][row], t['rows'][row]), o
    return ('r1+r2', t['rows'][row], EVAL_L40), o


def _ap(lines, i, hdr, stop):
    """(bev, 3d) of the first `hdr` block at or after line i and before a line containing `stop`, else None."""
    for k in range(i, len(lines) - 3):
        if stop and stop in lines[k] and k > i:
            return None
        if lines[k].strip().endswith(hdr):
            return (float(lines[k + 2].split(':')[-1].split(',')[0]), float(lines[k + 3].split(':')[-1].split(',')[0]))
    return None


def parse(lines):
    """{'train': {...} or None, 'tags': {tag: {...}}, 'first_run': W&B id of the log's first run}."""
    # The training part ends where test.py's first argument dump starts (a re-scoring); train.py's own in-run evaluation
    # also logs through test.py ("Epoch 30 has been evaluated"), so any test.py line would cut it short.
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
        out['train'] = dict(cfg_file=cfg_file, dataset=cfgval('DATA_CONFIG_TAR.DATASET'),
                            lidar=cfgval('DATA_CONFIG_TAR.LIDAR_CONFIG'), test_split=cfgval('DATA_CONFIG_TAR.DATA_SPLIT.test'),
                            car=None, ped=None)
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


def value(parsed, target, row, job, how, train_cfg, score_cfg, seed=666):
    """The job's value: dict(car, ped, scorings, spread) or dict(problem=...)."""
    t = TARGETS[target]
    tag = lambda r: 'i98_%s_%s_x4_s%s_%s_r%d' % (target, row, seed, job, r)  # noqa: E731
    sc, problems = [], []
    if how == 'inrun+r2':
        tr = parsed['train']
        if tr is None or tr['cfg_file'] != train_cfg:
            problems.append('training log of %s is not train.py on %s (%s)' % (job, train_cfg, tr and tr['cfg_file']))
        elif (tr['dataset'], tr['lidar'], tr['test_split']) != ('LyftDataset', str(t['lidar']), 'val'):
            problems.append('the in-run evaluation of %s is not Lyft-%d val (%s, LIDAR_CONFIG %s, test %s)' % (
                job, t['lidar'], tr['dataset'], tr['lidar'], tr['test_split']))
        elif tr['car'] is None:
            problems.append('no in-run epoch-%d Car block in %s' % (EPOCH, job))
        else:
            sc.append(dict(name='in-run', car=tr['car'], ped=tr['ped'], wandb=parsed['first_run']))
        want = [2]
    else:
        want = [1, 2]
    for r in want:
        s = parsed['tags'].get(tag(r))
        if s is None or s['car'] is None:
            problems.append('scoring %s missing' % tag(r))
            continue
        ck = '/run-' if parsed['first_run'] is None else '-%s/' % parsed['first_run']
        if s['cfg_file'] != score_cfg or not (s['ckpt'] or '').endswith('checkpoint_epoch_%d.pth' % EPOCH) \
                or ck not in (s['ckpt'] or ''):
            problems.append('scoring %s ran on %s / %s, want %s on epoch %d of run %s' % (
                tag(r), s['cfg_file'], s['ckpt'], score_cfg, EPOCH, parsed['first_run']))
            continue
        sc.append(dict(name='r%d' % r, car=s['car'], ped=s['ped'], wandb=s['wandb']))
    if problems:
        return dict(problem='; '.join(problems))
    car = tuple((sc[0]['car'][m] + sc[1]['car'][m]) / 2 for m in (0, 1))
    ped = tuple((sc[0]['ped'][m] + sc[1]['ped'][m]) / 2 for m in (0, 1)) if all(x['ped'] for x in sc) else None
    return dict(car=car, ped=ped, spread=abs(sc[0]['car'][0] - sc[1]['car'][0]), scorings=sc)


def read(row_lines, oracle_lines, target, row, row_job, oracle_job):
    (how, tcfg, scfg), (ohow, ocfg, oscfg) = plan(target, row)
    r = value(parse(row_lines), target, row, row_job, how, tcfg, scfg)
    o = value(parse(oracle_lines), target, 'O', oracle_job, ohow, ocfg, oscfg)
    out = dict(target=target, row=row, row_job=row_job, oracle_job=oracle_job, row_value=r, oracle_value=o)
    if 'problem' in r or 'problem' in o:
        out['problem'] = '; '.join(x['problem'] for x in (r, o) if 'problem' in x)
    else:
        out['o_minus_row'] = (o['car'][0] - r['car'][0], o['car'][1] - r['car'][1])
    return out


def report(out):
    T, R = out['target'], out['row']
    if 'problem' in out:
        return 'item 98 %s row %s: PROBLEM %s (row job %s, oracle job %s)\n' % (T, R, out['problem'], out['row_job'],
                                                                               out['oracle_job'])
    L = ['item 98 %s row %s: x4 IA-SSD %s (seed 666) against O %s, Lyft-%s val, epoch %d, Car AP_R40 IoU 0.7, each the '
         'mean of two scorings' % (T, R, out['row_job'], out['oracle_job'], T[1:], EPOCH)]
    for name, v in (('%s %s' % (R, out['row_job']), out['row_value']), ('O %s' % out['oracle_job'], out['oracle_value'])):
        L.append('  %-9s BEV / 3D %.2f / %.2f (%s; BEV differs by %.2f)' % (
            name, v['car'][0], v['car'][1], ', '.join('%s %.2f / %.2f W&B %s' % (s['name'], s['car'][0], s['car'][1],
                                                                                s['wandb']) for s in v['scorings']),
            v['spread']))
    L.append('  O - %s: %+.2f BEV / %+.2f 3D (one seed; no word)' % (R, out['o_minus_row'][0], out['o_minus_row'][1]))
    if out['row_value']['ped'] and out['oracle_value']['ped']:
        L.append('  beside, Pedestrian AP_R40 IoU 0.5 BEV / 3D: %s %.2f / %.2f, O %.2f / %.2f' % (
            R, out['row_value']['ped'][0], out['row_value']['ped'][1], out['oracle_value']['ped'][0],
            out['oracle_value']['ped'][1]))
    return '\n'.join(L) + '\n'


def log_lines(job):
    err = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
    assert len(err) == 1, (job, err)
    return open(err[0], errors='replace').read().replace('\r', '\n').split('\n')


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    target, row, row_job, oracle_job = argv[1], argv[2], argv[3], argv[4]
    out = read(log_lines(row_job), log_lines(oracle_job), target, row, row_job, oracle_job)
    text = report(out)
    print(text, end='')
    if len(argv) > 5:
        d = Path(argv[5])
        d.mkdir(parents=True, exist_ok=True)
        (d / ('item98_%s_%s.txt' % (target, row))).write_text(text)
        (d / ('item98_%s_%s.json' % (target, row))).write_text(json.dumps(out, indent=1, default=str))
    return 1 if 'problem' in out else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
