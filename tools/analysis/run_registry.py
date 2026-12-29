"""Run registry for the manuscript (paper session's request, referee round 6, M5; experiments_md 20261003_05 §5 item 90).
One CSV row per Slurm job id that the manuscript's % comments cite, built from the job's own records only:

    python3 analysis/run_registry.py --sacct MANUSCRIPT_REPO COMMIT SACCT.json   (on the master: sacct is empty on nodes)
    python3 analysis/run_registry.py MANUSCRIPT_REPO COMMIT OUT.csv [SACCT.json]

Sources, per job (nothing is typed by hand):
  - manuscript: the % comment lines of draft_20261102/{draft_en,supplement_en}.tex at COMMIT that name the job (the first
    one is kept as `manuscript_comment`). Ranges written a-b (b - a <= 10) are expanded. A five-digit number counts as a
    job only if a Slurm log or sacct record exists for it; the rest are listed in OUT.unmatched.txt.
  - Slurm: sacct (state, start, end, elapsed, node, name, GPUs allocated) and the log pair tools/logs/{output,error}_<job>_*.txt
    (ST3D, then UADA3D).
  - the log: cfg_file, ckpt (evaluation jobs), seed (`seed` line; else `--fix_random_seed` with the commit's
    train.py seeding 666), global batch and GPUs, sync_bn, epochs, the launcher's `code frozen at <sha>` line, the
    W&B run id, and the LAST evaluation block: epoch, Car AP_R40 at 0.7 (BEV, 3D; second column = KITTI moderate)
    and Pedestrian AP_R40 at 0.5 BEV.
  - W&B run directory (/home/koyama/data/wandb or tools/wandb): git.commit and args from wandb-metadata.json; whether a
    copy of the config file is stored in files/; whether a diff.patch exists.
  - experiments_md: the T05 items whose text names the job. The DECLARING item is the one among them fixed latest
    but not after the job's start; its fixed time is the heading's "design FIXED <time>" (else the commit that first
    contains the heading). Blank when no T05 item naming the job was fixed before it started (older runs, whose rule
    lives in the dated reports). Also the first experiments_md commit, in any file, that adds a line naming the job
    (one pass over the history), and whether it predates the job's END (the job was on record before its result).
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ST3D = Path('/home/koyama/code/ST3D')
UADA = Path('/home/koyama/code/UADA3D')
EXP = Path('/home/koyama/code/experiments_md')
T05 = '20261003_05_topic_paper_strategy_and_plans.md'
WANDB_DIRS = [Path('/home/koyama/data/wandb'), ST3D / 'tools' / 'wandb']
TEX = ('draft_20261102/draft_en.tex', 'draft_20261102/supplement_en.tex')
NUM = re.compile(r'(?<![\d.])([23]\d{4})(?![\d.])')
RANGE = re.compile(r'(?<![\d.])([23]\d{4})-([23]\d{4})(?![\d.])')
FIELDS = ['job', 'manuscript_files', 'manuscript_comment', 'kind', 'entry_point', 'slurm_name', 'state', 'start', 'end',
          'elapsed', 'node', 'alloc_gpus', 'wandb_run', 'wandb_url', 'config', 'checkpoint_run', 'checkpoint_epoch', 'seed', 'seed_source',
          'gpus', 'global_batch', 'sync_bn', 'epochs', 'commit', 'commit_source', 'commit_reachable', 'config_in_commit',
          'config_first_commit', 'config_copy_in_wandb', 'config_copy_equals_commit', 'log_cfg_lines', 'diff_patch', 'eval_epoch', 'car_bev_r40_07', 'car_3d_r40_07', 'ped_bev_r40_05',
          't05_items', 'declaring_item', 'declaring_item_fixed', 'declaring_item_commit',
          'first_record_commit', 'first_record_file', 'first_record_before_end', 'log_files', 'not_recovered']


def sh(*a, cwd=None):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ''


def manuscript_jobs(repo, commit):
    jobs = {}
    for tex in TEX:
        text = sh('git', 'show', '%s:%s' % (commit, tex), cwd=repo)
        for line in text.splitlines():
            i = line.find('%')
            while i > 0 and line[i - 1] == '\\':
                i = line.find('%', i + 1)
            if i < 0:
                continue
            c = line[i:].strip()
            found = [int(x) for x in NUM.findall(c)]
            for a, b in RANGE.findall(c):
                a, b = int(a), int(b)
                if 0 < b - a <= 10:
                    found += list(range(a, b + 1))
            for j in found:
                e = jobs.setdefault(j, dict(files=set(), comment=c))
                e['files'].add(Path(tex).stem)
    return jobs


def log_files(job):
    for base in (ST3D / 'tools' / 'logs', UADA / 'tools' / 'logs'):
        f = sorted(glob.glob(str(base / f'error_{job}_*.txt'))) + sorted(glob.glob(str(base / f'output_{job}_*.txt')))
        if f:
            return f
    return []


def sacct(jobs):
    out = {}
    ids = ','.join(str(j) for j in sorted(jobs))
    txt = sh('sacct', '-X', '-n', '-P', '-S', '2025-01-01', '-j', ids, '-o',
             'JobID,JobName,State,Start,End,Elapsed,NodeList,AllocTRES')
    for line in txt.splitlines():
        p = line.split('|')
        if p and p[0].isdigit():
            g = re.search(r'gres/gpu=(\d+)', p[7])
            out[int(p[0])] = dict(slurm_name=p[1], state=p[2], start=p[3], end=p[4], elapsed=p[5], node=p[6],
                                  alloc_gpus=g.group(1) if g else '0')
    return out


def read_log(files):
    text = ''
    for f in files:
        try:
            text += open(f, errors='replace').read().replace('\r', '\n') + '\n'
        except OSError:
            pass
    return text


def first(pat, text, group=1):
    m = re.search(pat, text, re.M)
    return m.group(group).strip() if m else ''


def last_eval(text):
    idx = [m.start() for m in re.finditer(r'Performance of EPOCH\s*(\S+)', text)]
    if not idx:
        return {}
    blk = text[idx[-1]:]
    ep = first(r'Performance of EPOCH\s*(\S+)', blk)
    out = dict(eval_epoch=ep)
    m = re.search(r'^Car AP_R40@0\.70, 0\.70, 0\.70:\s*\n.*\n\s*bev\s+AP:([^\n]+)\n\s*3d\s+AP:([^\n]+)', blk, re.M)
    if m:
        out['car_bev_r40_07'] = m.group(1).split(',')[1].strip() if ',' in m.group(1) else m.group(1).strip()
        out['car_3d_r40_07'] = m.group(2).split(',')[1].strip() if ',' in m.group(2) else m.group(2).strip()
    m = re.search(r'^Pedestrian AP_R40@0\.50, 0\.50, 0\.50:\s*\n.*\n\s*bev\s+AP:([^\n]+)', blk, re.M)
    if m:
        out['ped_bev_r40_05'] = m.group(1).split(',')[1].strip() if ',' in m.group(1) else m.group(1).strip()
    return out


def wandb_dir(run):
    for d in WANDB_DIRS:
        g = glob.glob(str(d / f'run-*-{run}'))
        if g:
            return Path(g[0])
    return None


def t05_index():
    lines = (EXP / T05).read_text().splitlines()
    items, cur, head = [], None, re.compile(r'^\s{4,6}- \*\*Item ([0-9]+[a-z′\']*)\b')
    for i, line in enumerate(lines):
        m = head.match(line)
        if m:
            cur = dict(item=m.group(1), start=i, heading=line.strip(), text=[])
            items.append(cur)
        if cur is not None:
            cur['text'].append(line)
    for it in items:
        h = re.sub(r'\s+', ' ', ' '.join(it['text'][:8]))
        m = re.search(r'fixed (\d{4}-)?(\d{2}-\d{2} \d{1,2}:\d{2})\b', h, re.I)
        it['fixed'] = ((m.group(1) or '2026-') + m.group(2)) if m else ''
        it['blob'] = '\n'.join(it['text'])
    return items


_commit_cache = {}


def item_commit(item):
    key = item['item']
    if key not in _commit_cache:
        needle = '- **Item %s,' % key
        out = sh('git', 'log', '--reverse', '--format=%h %ci', '-S', needle, '--', T05, cwd=EXP).splitlines()
        _commit_cache[key] = out[0] if out else ''
    return _commit_cache[key]


def when(x):
    """'2026-11-29 01:52', '2026-11-29T01:52:10' or '2026-11-29 01:53:19 +0900' -> comparable string (JST)."""
    m = re.match(r'(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})', x or '')
    return '%s %02d:%s' % (m.group(1), int(m.group(2)), m.group(3)) if m else ''


def first_records(jobs):
    """One pass over experiments_md's history: the first commit adding a line that names each job."""
    want, found = set(jobs), {}
    p = subprocess.Popen(['git', 'log', '--reverse', '--format=@@@ %h %ci', '-p', '--unified=0', '--no-color'],
                         cwd=EXP, stdout=subprocess.PIPE, text=True, errors='replace')
    cur, fname = '', ''
    for line in p.stdout:
        if line.startswith('@@@ '):
            cur = line[4:].strip()
        elif line.startswith('+++ '):
            fname = line[6:].strip() if line.startswith('+++ b/') else ''
        elif line.startswith('+') and want:
            for x in NUM.findall(line):
                j = int(x)
                if j in want:
                    found[j] = (cur, fname)
                    want.discard(j)
    p.wait()
    return found


def main(argv):
    if len(argv) not in (4, 5):
        print(__doc__)
        return 2
    if argv[1] == '--sacct':
        cand = manuscript_jobs(argv[2], argv[3])
        acct = sacct(cand)
        Path(argv[4]).write_text(json.dumps(acct, indent=0))
        print('%d of %d candidates in sacct -> %s' % (len(acct), len(cand), argv[4]))
        return 0
    repo, commit, out = argv[1], argv[2], Path(argv[3])
    cand = manuscript_jobs(repo, commit)
    if len(argv) == 5:
        acct = {int(k): v for k, v in json.load(open(argv[4])).items()}
    else:
        acct = sacct(cand)
    jobs = {j: e for j, e in cand.items() if j in acct or log_files(j)}
    unmatched = sorted(set(cand) - set(jobs))
    items = t05_index()
    firsts = first_records(jobs)
    rows = []
    for j in sorted(jobs):
        e = jobs[j]
        r = {k: '' for k in FIELDS}
        r.update(job=j, manuscript_files='+'.join(sorted(e['files'])), manuscript_comment=e['comment'][:300])
        r.update(acct.get(j, {}))
        lf = log_files(j)
        r['log_files'] = ' '.join(os.path.basename(f) for f in lf)
        text = read_log(lf)
        missing = []
        if not lf:
            missing.append('no Slurm log')
        r['config'] = first(r'INFO\]\s+cfg_file\s+(\S+)', text)
        r['log_cfg_lines'] = len(re.findall(r'INFO\]\s+cfg\.\S+: ', text)) if r['config'] else ''
        ck = first(r'INFO\]\s+ckpt\s+(\S+)', text)
        ep = first(r'(\w+)\.py\s+\d+\s+INFO\]\s+cfg_file', text)
        r['entry_point'] = ep + '.py' if ep else ''
        if ep in ('train', 'adaptive_train'):
            r['kind'] = 'training'
        elif ep:
            r['kind'] = 'evaluation'
        else:
            r['kind'] = 'analysis (%s, no detector run)' % ('CPU' if r.get('alloc_gpus') == '0' else 'script')
        if ck and ck != 'None':
            r['checkpoint_run'] = first(r'run-\d+_\d+-([a-z0-9]{8})', ck)
            r['checkpoint_epoch'] = first(r'checkpoint_epoch_(\d+)', ck)
        r['wandb_run'] = first(r'run-\d{8}_\d{6}-([a-z0-9]{8})', first(r'Run data is saved locally in (\S+)', text))
        if r['wandb_run']:
            r['wandb_url'] = 'https://wandb.ai/nagisa/%s/runs/%s' % ('uada3d' if 'UADA3D' in (lf[0] if lf else '') else 'st3d',
                                                                    r['wandb_run'])
        r['epochs'] = first(r'INFO\]\s+epochs\s+(\S+)', text) if r['kind'] == 'training' else ''
        r['sync_bn'] = first(r'INFO\]\s+sync_bn\s+(\S+)', text)
        gb = re.search(r'global batch size: (\d+) \((\d+) per GPU x (\d+) GPUs?\)', text)
        if gb:
            r['global_batch'], r['gpus'] = gb.group(1), gb.group(3)
        seed = first(r'INFO\]\s+seed\s+(\S+)', text)
        frozen = first(r'=== code frozen at ([0-9a-f]{7,40})', text)
        meta = {}
        wd = wandb_dir(r['wandb_run']) if r['wandb_run'] else None
        if wd and (wd / 'files' / 'wandb-metadata.json').exists():
            try:
                meta = json.load(open(wd / 'files' / 'wandb-metadata.json'))
            except ValueError:
                meta = {}
        wcommit = (meta.get('git') or {}).get('commit', '')
        if frozen:
            r['commit'], r['commit_source'] = frozen, 'launcher log (HEAD at job start)'
        elif wcommit:
            r['commit'], r['commit_source'] = wcommit[:10], 'W&B metadata git.commit'
        elif r.get('start') and r['start'] not in ('Unknown', 'None'):
            c = sh('git', 'log', '-1', '--format=%h', '--before=' + r['start'], 'v20260919_IEEE_Access', cwd=ST3D).strip()
            r['commit'], r['commit_source'] = c, 'inferred: branch head at job start (no record)'
            missing.append('commit not recorded')
        if frozen and wcommit and not wcommit.startswith(frozen):
            r['commit_source'] += '; W&B says ' + wcommit[:10]
        if r['commit']:
            ok = subprocess.run(['git', 'cat-file', '-e', r['commit'] + '^{commit}'], cwd=ST3D).returncode == 0
            r['commit_reachable'] = 'yes' if ok else 'no'
            if not ok:
                missing.append('commit unreachable')
            if ok and r['config']:
                inc = subprocess.run(['git', 'cat-file', '-e', '%s:tools/%s' % (r['commit'], r['config'])], cwd=ST3D,
                                     capture_output=True).returncode == 0
                r['config_in_commit'] = 'yes' if inc else 'no'
                fc = sh('git', 'log', '--all', '--reverse', '--format=%h %ci', '--', 'tools/' + r['config'],
                        cwd=ST3D).splitlines()
                r['config_first_commit'] = fc[0] if fc else ''
                if not inc:
                    missing.append('config not in the commit (uncommitted at job start)')
        if seed:
            r['seed'], r['seed_source'] = seed, 'log'
        elif r['kind'] == 'training' and first(r'INFO\]\s+fix_random_seed\s+(\S+)', text) == 'True':
            tp = sh('git', 'show', '%s:tools/%s' % (r['commit'], r['entry_point']), cwd=ST3D) \
                if r['commit_reachable'] == 'yes' else ''
            if 'set_random_seed(666)' in tp:
                r['seed'], r['seed_source'] = '666', '--fix_random_seed (%s at the commit seeds 666)' % r['entry_point']
            else:
                missing.append('seed not recorded')
        elif r['kind'] == 'training':
            r['seed_source'] = 'unseeded (no --fix_random_seed)' if text else ''
        if wd:
            files = os.listdir(wd / 'files') if (wd / 'files').exists() else []
            r['config_copy_in_wandb'] = 'yes' if r['config'] and os.path.basename(r['config']) in files else 'no'
            # the copy W&B stored (the top-level config as run) against the file at the run's commit, or, when the
            # config was not yet committed, against its first committed version
            ref = r['commit'] if r['config_in_commit'] == 'yes' else r['config_first_commit'].split(' ')[0]
            if r['config_copy_in_wandb'] == 'yes' and ref:
                at = sh('git', 'show', '%s:tools/%s' % (ref, r['config']), cwd=ST3D)
                copy = (wd / 'files' / os.path.basename(r['config'])).read_text(errors='replace')
                r['config_copy_equals_commit'] = ('yes' if at == copy else 'no') + (
                    '' if r['config_in_commit'] == 'yes' else ' (first committed version %s)' % ref)
            r['diff_patch'] = 'yes' if 'diff.patch' in files else 'no'
        elif r['wandb_run']:
            missing.append('W&B directory not on disk')
        elif not r['kind'].startswith('analysis'):
            missing.append('no W&B run')
        r.update(last_eval(text))
        hits = [it for it in items if re.search(r'(?<![\d.])%d(?![\d.])' % j, it['blob'])]
        r['t05_items'] = ' '.join(dict.fromkeys(it['item'] for it in hits))
        start = when(r.get('start'))
        best = None
        for it in dict((it['item'], it) for it in hits).values():
            t = when(it['fixed']) or when(item_commit(it).split(' ', 1)[1] if item_commit(it) else '')
            if t and start and t <= start and (best is None or t > best[0]):
                best = (t, it)
        if best:
            r['declaring_item'], r['declaring_item_fixed'] = best[1]['item'], best[1]['fixed'] or 'no stamp in heading'
            r['declaring_item_commit'] = item_commit(best[1])
        fr = firsts.get(j)
        if fr:
            r['first_record_commit'], r['first_record_file'] = fr
            end = when(r.get('end'))
            r['first_record_before_end'] = ('yes' if when(fr[0].split(' ', 1)[1]) <= end else 'no') if end else ''
        r['not_recovered'] = '; '.join(missing)
        rows.append(r)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    Path(str(out) + '.unmatched.txt').write_text(
        'five-digit numbers in the % comments with no Slurm log and no sacct record (values, counts, other ids):\n' +
        '\n'.join('%d\t%s' % (j, cand[j]['comment'][:200]) for j in unmatched) + '\n')
    n = len(rows)
    print('%d jobs (of %d candidates; %d unmatched) -> %s' % (n, len(cand), len(unmatched), out))
    print('  declaring T05 item found     %d' % sum(bool(r['declaring_item']) for r in rows))
    print('  first record before its end  %d' % sum(r['first_record_before_end'] == 'yes' for r in rows))
    for k in ('no Slurm log', 'no W&B run', 'W&B directory not on disk', 'commit not recorded', 'commit unreachable',
              'config not in the commit', 'seed not recorded'):
        c = sum(k in r['not_recovered'] for r in rows)
        print('  %-28s %d' % (k, c))
    print('  diff.patch present           %d' % sum(r['diff_patch'] == 'yes' for r in rows))
    print('  config copy = file at commit %d of %d with a copy' % (
        sum(r['config_copy_equals_commit'].startswith('yes') for r in rows),
        sum(bool(r['config_copy_equals_commit']) for r in rows)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
