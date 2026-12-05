"""Where the cluster time of our jobs goes (experiments_md 20261003_14 §2; user 2026-12-05 「どこに時間がかかっているのだろうか」).
CPU only, stdlib only, reads sacct and each job's own logs (ST3D/tools/logs/error_<jobid>_*.txt).

    python3 analysis/time_budget.py <since YYYY-MM-DD | sacct dump file> <out.tsv>

Per GPU job (AllocTRES gpu > 0, elapsed >= 20 min) it writes one row:
  queue h (Eligible -> Start: real waiting, dependency time excluded), elapsed h, GPUs, node, state, config,
  setup h (job start -> "Start training"), training h ("Start training" -> "End training"), of which iteration h (sum over
  epochs of the train bar's final elapsed) and pseudo-label h (generate_ps bars), eval h (EVALUATION start -> end pairs),
  epochs, iterations per epoch, s/it (iteration h / iterations).
Then prints totals in GPU-hours per phase and, per config and layout, each node's s/it against the config's median.
Jobs without a training loop (evaluations, --wrap scripts) count as "other" in full.
"""
import collections
import datetime as dt
import glob
import os
import re
import subprocess
import sys

LOGS = '/home/koyama/code/ST3D/tools/logs'
TS = re.compile(rb'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ ')
BAR = re.compile(rb'^(train|generate_ps_e\d+|eval)[^|]*\|[^|]*\| *(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<')
CFG = re.compile(rb'INFO\]  cfg_file +(\S+)')


def secs(t):
    return dt.datetime.strptime(t, '%Y-%m-%dT%H:%M:%S').timestamp() if t not in ('Unknown', 'None', '') else None


SACCT_FIELDS = 'JobID,JobName,Submit,Eligible,Start,End,ElapsedRaw,AllocTRES,NodeList,State'


def sacct(since):
    """sacct rows; `since` may name a file holding `sacct -X -n -P -o SACCT_FIELDS` output (compute nodes return nothing
    from sacct, so the master writes the file and the CPU job reads it)."""
    if os.path.isfile(since):
        out = open(since).read()
    else:
        out = subprocess.run(['sacct', '-u', os.environ.get('USER', 'koyama'), '-X', '-n', '-P', '-S', since,
                              '-o', SACCT_FIELDS], capture_output=True, text=True).stdout
    for line in out.splitlines():
        f = line.split('|')
        if len(f) < 10 or not f[0].isdigit():
            continue
        m = re.search(r'gres/gpu=(\d+)', f[7])
        yield dict(job=f[0], name=f[1], submit=secs(f[2]), eligible=secs(f[3]), start=secs(f[4]), end=secs(f[5]),
                   elapsed=int(f[6] or 0), gpus=int(m.group(1)) if m else 0, node=f[8], state=f[9].split()[0])


def parse_log(path):
    """Phase times from one error log (tqdm writes \\r, so split on both)."""
    data = open(path, 'rb').read()
    first = start_tr = end_tr = None
    evals, ev_open, cfg = 0.0, None, None
    bars = collections.defaultdict(list)          # name -> list of (n, total, elapsed) in order
    for line in re.split(rb'[\r\n]', data):
        m = TS.match(line)
        if m:
            t = dt.datetime.strptime(m.group(1).decode(), '%Y-%m-%d %H:%M:%S').timestamp()
            first = first or t
            if b'Start training' in line and start_tr is None:
                start_tr = t
            elif b'End training' in line:
                end_tr = t
            elif b'EVALUATION start' in line or (b'EVALUATION' in line and b'end' not in line and b'EPOCH' in line):
                ev_open = t
            elif b'EVALUATION end' in line and ev_open is not None:
                evals += t - ev_open
                ev_open = None
            if cfg is None:
                c = CFG.search(line)
                if c:
                    cfg = c.group(1).decode()
            continue
        b = BAR.match(line)
        if b:
            h = int(b.group(4) or 0)
            bars[b.group(1).decode()[:11]].append((int(b.group(2)), int(b.group(3)), h * 3600 + int(b.group(5)) * 60 +
                                                   int(b.group(6))))
    def per_run(seq):
        """Split a bar's updates into runs (n drops = a new epoch / pass); final elapsed and total per run."""
        runs, last = [], None
        for n, tot, el in seq:
            if last is None or n < last[0] or tot != last[1]:
                runs.append([n, tot, el])
            else:
                runs[-1] = [n, tot, max(el, runs[-1][2])]
            last = (n, tot)
        return runs
    tr = per_run(bars.get('train', []))
    ps = [r for k, v in bars.items() if k.startswith('generate_ps') for r in per_run(v)]
    it_s = sum(r[2] for r in tr)
    its = sum(r[0] for r in tr)
    return dict(cfg=cfg, first=first, start_tr=start_tr, end_tr=end_tr, iter_h=it_s / 3600, iters=its,
                epochs=len(tr), per_epoch=max((r[1] for r in tr), default=0), ps_h=sum(r[2] for r in ps) / 3600,
                eval_h=evals / 3600)


def main():
    since, out = sys.argv[1], sys.argv[2]
    rows = []
    for j in sacct(since):
        if j['gpus'] == 0 or j['elapsed'] < 1200 or j['start'] is None:
            continue
        logs = sorted(glob.glob('%s/error_%s_*.txt' % (LOGS, j['job'])))
        p = parse_log(logs[0]) if logs else {}
        el_h = j['elapsed'] / 3600
        queue_h = (j['start'] - (j['eligible'] or j['submit'])) / 3600
        setup_h = ((p['start_tr'] - j['start']) / 3600) if p.get('start_tr') else 0.0
        train_h = ((p['end_tr'] - p['start_tr']) / 3600) if p.get('start_tr') and p.get('end_tr') else \
            (((j['end'] or j['start']) - p['start_tr']) / 3600 if p.get('start_tr') else 0.0)
        r = dict(job=j['job'], name=j['name'], state=j['state'], node=j['node'], gpus=j['gpus'],
                 cfg=(p.get('cfg') or '-').replace('cfgs/', ''), queue_h=queue_h, elapsed_h=el_h, setup_h=setup_h,
                 train_h=train_h, iter_h=p.get('iter_h', 0.0), ps_h=p.get('ps_h', 0.0), eval_h=p.get('eval_h', 0.0),
                 epochs=p.get('epochs', 0), per_epoch=p.get('per_epoch', 0),
                 s_it=(p['iter_h'] * 3600 / p['iters']) if p.get('iters') else 0.0)
        r['other_h'] = max(0.0, el_h - r['setup_h'] - r['iter_h'] - r['ps_h'] - r['eval_h'])
        rows.append(r)
    keys = ['job', 'name', 'state', 'node', 'gpus', 'cfg', 'queue_h', 'elapsed_h', 'setup_h', 'train_h', 'iter_h', 'ps_h',
            'eval_h', 'other_h', 'epochs', 'per_epoch', 's_it']
    with open(out, 'w') as f:
        f.write('\t'.join(keys) + '\n')
        for r in rows:
            f.write('\t'.join(('%.3f' % r[k]) if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')
    gh = lambda k, sel=lambda r: True: sum(r[k] * r['gpus'] for r in rows if sel(r))  # noqa: E731
    total = gh('elapsed_h')
    print('%d GPU jobs since %s, %.0f GPU-h allocated (%.0f job-h); queue (eligible -> start) %.0f job-h'
          % (len(rows), since, total, sum(r['elapsed_h'] for r in rows), sum(r['queue_h'] for r in rows)))
    for k in ('setup_h', 'iter_h', 'ps_h', 'eval_h', 'other_h'):
        print('  %-9s %7.0f GPU-h  %5.1f %%' % (k, gh(k), 100 * gh(k) / max(total, 1e-9)))
    loop = [r for r in rows if r['iter_h'] > 0]
    print('  jobs with a training loop: %d of %d, %.0f GPU-h' % (len(loop), len(rows), gh('elapsed_h', lambda r: r['iter_h'] > 0)))
    print('\nPer config and layout (>= 2 jobs): s/it by node against the median of that config')
    by = collections.defaultdict(list)
    for r in loop:
        if r['s_it'] > 0:
            by[(r['cfg'], r['gpus'])].append(r)
    node_ratio = collections.defaultdict(list)
    for (cfg, g), rs in sorted(by.items(), key=lambda kv: -sum(x['iter_h'] * x['gpus'] for x in kv[1])):
        if len(rs) < 2:
            continue
        med = sorted(x['s_it'] for x in rs)[len(rs) // 2]
        print('  %s (%d GPU, %d jobs, median %.3f s/it): %s' % (cfg, g, len(rs), med, ', '.join(
            '%s %s %.2f' % (x['job'], x['node'], x['s_it'] / med) for x in sorted(rs, key=lambda x: x['s_it']))))
        for x in rs:
            node_ratio[x['node']].append(x['s_it'] / med)
    print('\nPer node: s/it relative to the config median (jobs that have a same-config partner)')
    for n, v in sorted(node_ratio.items(), key=lambda kv: -sorted(kv[1])[len(kv[1]) // 2]):
        v = sorted(v)
        print('  %-8s n=%3d median %.2f  [%.2f, %.2f]' % (n, len(v), v[len(v) // 2], v[0], v[-1]))
    print('\nLargest consumers (GPU-h): name, cfg, GPUs, elapsed h, iteration / pseudo-label / eval / setup / other h, s/it')
    for r in sorted(rows, key=lambda r: -r['elapsed_h'] * r['gpus'])[:25]:
        print('  %s %-11s %-60s %d %5.1f | %5.1f / %4.1f / %4.1f / %4.2f / %4.1f | %.3f' % (
            r['job'], r['name'][:11], r['cfg'][:60], r['gpus'], r['elapsed_h'], r['iter_h'], r['ps_h'], r['eval_h'],
            r['setup_h'], r['other_h'], r['s_it']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
