"""Item 120, IA-SSD's density term at a second training seed on six targets (experiments_md 20261003_05 §5 item 120; ANALYSIS:
target labels train and score). Host python is enough (stdlib only).

    python3 analysis/item120_read.py [OUT_DIR]       reads every row of OUT_DIR/jobs.tsv that has finished

Rows: item 98's x4 IA-SSD oracle O and density row C1 (random thinning to nuScenes' points per range bin) on Waymo, Lyft-64
(L64), KITTI, Lyft-40 (L40), PandaSet-64 (P64) and PandaSet-GT (PGT), retrained with --seed 667. OUT_DIR/jobs.tsv holds
"<target> <row> <job>" lines (default OUT_DIR /home/koyama/data/item120); Waymo O, scored in a job of its own as its twin was,
has a fourth column, the scoring job. Seed 666 is read from item 98's records (/home/koyama/data/item98/*.json).

A row's value is formed as item 98 formed it, by item 98's own readers: the mean of two scorings on Waymo, Lyft-64, KITTI and
Lyft-40, one rule-A scoring on P64 and PGT. Car AP_R40 at IoU 0.7, BEV (3D beside).

Procedure checks of a seed-667 row, else the row is not read: item 98's own checks (config, checkpoint of the job's own run,
epoch, tags, evaluation view), and item 118's twin check against the seed-666 job's training log (arguments differ in seed,
run_name and extra_tag only, the seed is 667 with fix_random_seed, the resolved configuration is identical, each point
calibration within 2 %). Waymo O is trained on 2 GPUs x 3 with sync BN as its twin; it alone also passes --ddp_sampler_seed
(the 2-GPU second-seed rule; the twin logged False), which the check requires.

Reading, III-C of the manuscript, per target, d_k = O_k - C1_k at k = 666, 667, by item 118's words.
"""
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
import item118_read as M  # noqa: E402
import item98_kitti_row_read as K  # noqa: E402
import item98_lyft_row_read as LY  # noqa: E402
import item98_pandaset_row_read as PS  # noqa: E402
import item98_row_read as W  # noqa: E402

OUT = '/home/koyama/data/item120'
R98 = Path('/home/koyama/data/item98')
SEED = 667
NAMES = {'W': 'Waymo', 'L64': 'Lyft-64', 'K': 'KITTI', 'L40': 'Lyft-40', 'P64': 'PandaSet-64', 'PGT': 'PandaSet-GT'}
TWIN = {('W', 'O'): 38380, ('W', 'C1'): 38483, ('L64', 'O'): 38490, ('L64', 'C1'): 38522, ('K', 'O'): 38484,
        ('K', 'C1'): 38544, ('L40', 'O'): 38489, ('L40', 'C1'): 38547, ('P64', 'O'): 38487, ('P64', 'C1'): 38610,
        ('PGT', 'O'): 38488, ('PGT', 'C1'): 38585}
TWIN_SCORING = {('W', 'O'): 38381}   # the Waymo oracle's two Waymo-val scorings ran in a 1-GPU job of their own
# CenterPoint's density terms at seeds 666 / 667 (T05 items 33c, 34, 37, 82; manuscript tab:latden), beside only.
CP = {'W': (7.85, 6.70), 'L64': (11.35, 10.28), 'K': (22.12, 12.63), 'L40': (12.58, 11.84), 'P64': (19.24, 17.13),
      'PGT': (38.29, 42.04)}


def waymo_o_value(train_lines, score_lines, job, seed=SEED):
    """The Waymo oracle's value from its scoring job's log, each scoring on the training job's own epoch-7 checkpoint."""
    first = LY.parse(train_lines)['first_run']
    tags = LY.parse(score_lines)['tags']
    want = '-%s/files/ckpt/checkpoint_epoch_%d.pth' % (first, M.EPOCH_W)
    prob = []
    for r in (1, 2):
        tag = 'i98_W_O_x4_s%s_%s_r%d' % (seed, job, r)
        s = tags.get(tag)
        if first is None or s is None or s['cfg_file'] != M.EVAL_W or not (s['ckpt'] or '').endswith(want):
            prob.append('scoring %s: %s, want %s on ...%s' % (tag, s and (s['cfg_file'], s['ckpt']), M.EVAL_W, want))
    if prob:
        return dict(problem='; '.join(prob))
    v = W.read(score_lines, job, 'O', seed)
    if 'problem' not in v:
        v['scorings'] = [dict(name='r%d' % (i + 1), wandb=w) for i, w in enumerate(v['wandb'])]
    return v


def new_value(target, row, job, out_dir, lines=None, seed=SEED, score_lines=None):
    """dict(car=(bev, 3d), spread, scorings) of a row trained at `seed`, or dict(problem=...)."""
    lines = lines if lines is not None else K.log_lines(job)
    if (target, row) == ('W', 'O'):
        return waymo_o_value(lines, score_lines, job, seed)
    if target in ('W', 'K', 'P64', 'PGT'):
        return M.new_value(target, row, job, out_dir, lines, seed)
    plan = LY.plan(target, 'C1')
    how, tcfg, scfg = plan[1] if row == 'O' else plan[0]
    p = LY.parse(lines)
    if p['train'] is None or p['train']['cfg_file'] != tcfg:
        return dict(problem='training log of %s is not train.py on %s' % (job, tcfg))
    return LY.value(p, target, row, job, how, tcfg, scfg, seed)


def old_value(target, row, root=R98):
    """The seed-666 value as item 98 recorded it (O from the C1 record, whose two job numbers are checked)."""
    if target == 'W':
        return tuple(json.load(open(root / ('item98_gate.json' if row == 'O' else 'item98_W_C1.json')))['car'])
    ps = target in ('P64', 'PGT')
    name = 'item98_%s_C1%s.json' % (target, '_read' if ps else '')
    d = json.load(open(root / name))
    if (int(d['row_job']), int(d['oracle_job'])) != (TWIN[(target, 'C1')], TWIN[(target, 'O')]) or 'problem' in d:
        raise ValueError('%s is not the record of %s / %s' % (name, TWIN[(target, 'C1')], TWIN[(target, 'O')]))
    return tuple(d['row_value' if row == 'C1' else 'oracle_value']['rule_a' if ps else 'car'])


def twin_check(target, row, new_lines, twin_lines, seed=SEED):
    """Item 118's twin check; Waymo O must also pass --ddp_sampler_seed (and keep --sync_bn), where its twin did not.

    Waymo O is the one 2-GPU row: the launcher draws its --tcp_port (the DDP rendezvous port) at random for every run, so
    the port is not compared there (item 118 had no 2-GPU row; 39781 drew 45452, its twin 38380 22442)."""
    a, b = M.setup(new_lines), M.setup(twin_lines)
    prob = []
    if (target, row) == ('W', 'O'):
        if (a['args'].get('ddp_sampler_seed'), a['args'].get('sync_bn')) != ('True', 'True'):
            prob.append('ddp_sampler_seed %s, sync_bn %s (want True, True)' % (a['args'].get('ddp_sampler_seed'),
                                                                               a['args'].get('sync_bn')))
        if a['args'].get('launcher') != 'pytorch' or not str(a['args'].get('tcp_port', '')).isdigit():
            prob.append('launcher %s, tcp_port %s (want pytorch and a port)' % (a['args'].get('launcher'),
                                                                               a['args'].get('tcp_port')))
        a['args'] = dict(a['args'], ddp_sampler_seed=b['args'].get('ddp_sampler_seed'), tcp_port=b['args'].get('tcp_port'))
    return prob + M.twin_problems(a, b, seed)


def jobs(out_dir):
    """{(target, row): (job, scoring job or None)} of OUT_DIR/jobs.tsv."""
    res = {}
    for line in open(Path(out_dir) / 'jobs.tsv'):
        f = line.split()
        if line.startswith('#') or not f:
            continue
        key = (f[0], f[1]) if len(f) >= 3 else None
        ok = key in TWIN and key not in res and len(f) == (4 if key == ('W', 'O') else 3)
        if not ok or int(f[2]) == TWIN[key] or (len(f) == 4 and int(f[3]) in (int(f[2]), TWIN_SCORING[key])):
            raise ValueError('bad jobs.tsv line: %s' % line.strip())
        res[key] = (int(f[2]), int(f[3]) if len(f) == 4 else None)
    return res


def read(out_dir=OUT):
    J = jobs(out_dir)
    res = dict(rows={}, terms={}, missing=[])
    for (t, r), twin in TWIN.items():
        job, sj = J.get((t, r), (None, None))
        if job is None or not M.finished(out_dir, job):
            res['missing'].append('%s %s (%s)' % (NAMES[t], r, job))
            continue
        lines = K.log_lines(job)
        prob = twin_check(t, r, lines, K.log_lines(twin))
        v = new_value(t, r, job, out_dir, lines, score_lines=K.log_lines(sj) if sj else None)
        if 'problem' in v:
            prob.append(v['problem'])
        res['rows'][t + '_' + r] = dict(job=job, twin=twin, scoring_job=sj, old=old_value(t, r),
                                        run=LY.parse(lines)['first_run'],
                                        **(dict(problem='; '.join(prob)) if prob else
                                           dict(car=v['car'], spread=v['spread'], scorings=v['scorings'])))
    for t in NAMES:
        o, c = res['rows'].get(t + '_O'), res['rows'].get(t + '_C1')
        if o and c and 'car' in o and 'car' in c:
            d = [(o['old'][m] - c['old'][m], o['car'][m] - c['car'][m]) for m in (0, 1)]
            res['terms'][t] = dict(bev=d[0], d3=d[1], mean=sum(d[0]) / 2, range=abs(d[0][0] - d[0][1]), word=M.word(d[0]))
    return res


def report(res):
    L = ['item 120: IA-SSD density term O - C1 at seeds 666 / 667, Car BEV AP_R40 at IoU 0.7']
    for k, x in res['rows'].items():
        t, r = k.split('_')
        if 'problem' in x:
            L.append('  %-11s %-2s %d (run %s): NOT READ: %s' % (NAMES[t], r, x['job'], x['run'], x['problem']))
        else:
            L.append('  %-11s %-2s 666 (%d) %.2f / %.2f   667 (%d, run %s) %.2f / %.2f   scorings %s%s%s' % (
                NAMES[t], r, x['twin'], *x['old'], x['job'], x['run'], *x['car'],
                ', '.join('%s %s' % (s['name'], s['wandb']) for s in x['scorings']),
                '' if x['spread'] is None else ', differ by %.2f' % x['spread'],
                '' if not x['scoring_job'] else ' (scoring job %d)' % x['scoring_job']))
    if res['missing']:
        L.append('  not finished: ' + ', '.join(res['missing']))
    for t, x in res['terms'].items():
        L.append('  %-11s O - C1 %+.2f / %+.2f, mean %+.2f, seeds %.2f apart: %s   (3D %+.2f / %+.2f; CenterPoint %+.2f / '
                 '%+.2f, %.2f apart)' % (NAMES[t], *x['bev'], x['mean'], x['range'], x['word'], *x['d3'], *CP[t],
                                         abs(CP[t][0] - CP[t][1])))
    if len(res['terms']) == len(NAMES):
        T = res['terms'].values()
        L.append('  above on %d of 6 targets; the two seeds within 3 AP on %d of 6 (CenterPoint: %d of 6)' % (
            sum(x['word'].startswith('above') for x in T), sum(x['range'] <= 3 for x in T),
            sum(abs(a - b) <= 3 for a, b in CP.values())))
    return '\n'.join(L) + '\n'


def main(argv):
    out_dir = argv[1] if len(argv) > 1 else OUT
    res = read(out_dir)
    text = report(res)
    print(text, end='')
    (Path(out_dir) / 'item120_read.txt').write_text(text)
    (Path(out_dir) / 'item120_read.json').write_text(json.dumps(res, indent=1, default=str))
    return 1 if any('problem' in x for x in res['rows'].values()) else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
