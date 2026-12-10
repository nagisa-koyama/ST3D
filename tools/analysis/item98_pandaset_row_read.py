"""Item 98, a PandaSet row of the x4 IA-SSD grid against its oracle O, rule A (experiments_md 20261003_05 §5 item 98;
ANALYSIS: target labels score only). Reads the rule-A files the row's job wrote and the jobs' error logs; host python is
enough (stdlib only).

    python3 analysis/item98_pandaset_row_read.py TARGET ROW ROW_JOB ORACLE_JOB [OUT_DIR]

TARGET is PGT (PandarGT) or P64 (Pandar64); ROW is P, L or C1 (O reads the oracle against itself). A job's value is Car
AP_R40 at IoU 0.7, BEV and 3D, under rule A (analysis/pandaset_eval_protocols.py: GT within 75 m holding >= 1 point of the
target sensor, predictions within 75 m), at epoch 115, from ONE scoring, as each oracle's gate was read:
- PGT: PandarGT val in the 60-deg cone, the IN-RUN epoch-115 result.pkl (analysis/pandaset_rule_a_of_jobs.sh <OUT_DIR>/
  item98_PGT_<ROW>.txt PGT_<ROW>=<job>:115:1:true, run inside the row's job; 38488: 82.15 / 73.37).
- P64: Pandar64 val over 360 deg. O 38487 is read from its in-run epoch-115 result.pkl (pandaset_rule_a_of_jobs.sh, device
  0, cone false) or, if that evaluation did not finish, from ONE eval-only re-scoring of its epoch-115 checkpoint in another
  job (scripts/_item98_pandar64_scorings_20261207.sh 38487 O; either is accepted, never both: the script refuses to write
  over an existing item98_P64_O.txt). The rows evaluate on nuScenes in-run (their DATA_CONFIG_TAR, not read), so their
  result.pkl is the eval-only scoring of the job's epoch-115 checkpoint with item98/iassd-x4-pb-evalonly-on-pandar64.yaml
  (the oracle's config under a second name), tag i98_P64_<ROW>_x4_s666_<job> (the same script, run inside the row's job,
  which writes <OUT_DIR>/item98_P64_<ROW>.{txt,json} and item98_P64_<ROW>_scoring.json naming the job that scored).
Procedure checks, else PROBLEM and no value: the training log is train.py on the row's (oracle's) config; the rule-A JSON
holds exactly the row's entry with the target's device and cone; its result.pkl is the job's own epoch-115 in-run file (the
job's first W&B run directory), or for a P64 row (and a re-scored P64 O) the eval-only scoring's file, which the scoring
job's log (the job's own, or the one item98_P64_<ROW>_scoring.json names) shows test.py writing with the scoring config, the
job's own epoch-115 checkpoint and that tag; the table's header is `as_scored rule_A` and its line holds the entry's label.
Printed: the row, O and O - row (rule A, BEV / 3D), the as-scored values beside. No bar and no word for a row: the Fig. 1
cells are formed from these values as for CenterPoint's grid (one seed, descriptive until the second). With ROW O (O read
against itself) the oracle's gate is printed: the bar (CenterPoint's oracle - 5) and passes / below bar. Writes
item98_<TARGET>_<ROW>_read.{txt,json} into OUT_DIR.
"""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
A = 'cfgs/da-ieee-access-analysis/item98/'
EPOCH = 115
EXTRA_TAG = '20261206_i98'
TARGETS = {
    'PGT': dict(name='PandarGT', device=1, cone=True, view='PandarGT val in the 60-deg cone',
                cfgs={'O': A + 'iassd-x4-oracle-pb-pandargt.yaml', 'P': A + 'iassd-x4-lattice-pb-pandargt.yaml',
                      'L': A + 'iassd-x4-latcount-pb-pandargt.yaml', 'C1': A + 'iassd-x4-density-pb-pandargt.yaml'},
                scoring=None),
    'P64': dict(name='Pandar64', device=0, cone=False, view='Pandar64 val over 360 deg',
                cfgs={'O': A + 'iassd-x4-oracle-pb-pandar64.yaml', 'P': A + 'iassd-x4-ringpattern-pb-pandaset2nuscenes.yaml',
                      'L': A + 'iassd-x4-latcount-pb-pandaset2nuscenes.yaml',
                      'C1': A + 'iassd-x4-global-fovcut-recount-pb-pandaset2nuscenes.yaml'},
                scoring=A + 'iassd-x4-pb-evalonly-on-pandar64.yaml'),
}
GATE = {'PGT': (76.75, 62.76), 'P64': (76.67, 64.26)}   # rule A, CenterPoint's oracle - 5 (T05 §5 item 98)
RUN_RE = re.compile(r'Run data is saved locally in \S*run-\d{8}_\d{6}-([a-z0-9]{8})')
CELL = r'(-?\d+\.\d+) /\s*(-?\d+\.\d+)'
LINE_RE = re.compile(r'^(?P<label>\S.*?)\s+' + CELL + r'\s+' + CELL + r'\s*$')


def scoring_tag(row, job, seed=666):
    return 'i98_P64_%s_x4_s%s_%s' % (row, seed, job)


def scoring_pkl(row, job, seed=666):
    """Where test.py writes the P64 eval-only scoring's predictions (output/<group>/<cfg stem>/<extra tag>/eval/...)."""
    return str(REPO / 'output' / 'da-ieee-access-analysis' / 'item98' / 'iassd-x4-pb-evalonly-on-pandar64' / EXTRA_TAG /
               'eval' / ('epoch_%d' % EPOCH) / 'val' / scoring_tag(row, job, seed) / 'result.pkl')


def parse_log(lines):
    """{'cfg_file': train.py's, 'first_run': W&B id of the log's first run, 'tests': [{cfg_file, ckpt, eval_tag}]}."""
    out = dict(cfg_file=None, first_run=None, tests=[])
    cur = None
    for line in lines:
        m = RUN_RE.search(line)
        if m and out['first_run'] is None:
            out['first_run'] = m.group(1)
        m = re.search(r'train\.py \d+ +INFO\] +cfg_file +(\S+)', line)
        if m and out['cfg_file'] is None:
            out['cfg_file'] = m.group(1)
        m = re.search(r'test\.py \d+ +INFO\] +(cfg_file|ckpt|eval_tag) +(\S+)\s*$', line)
        if m:
            if m.group(1) == 'cfg_file':
                cur = dict(cfg_file=m.group(2), ckpt=None, eval_tag=None)
                out['tests'].append(cur)
            elif cur is not None:
                cur[m.group(1)] = m.group(2)
    return out


def parse_table(text):
    """(protocols of the header, {label: ((as_scored bev, 3d), (rule_A bev, 3d))}) of a pandaset_eval_protocols table."""
    protos, rows = None, {}
    for line in text.split('\n'):
        s = line.strip()
        if s.startswith('row ') and protos is None:
            protos = s.split()[1:]
            continue
        if protos is None:
            continue
        m = LINE_RE.match(line)
        if m:
            g = [float(x) for x in m.groups()[1:]]
            rows[m.group('label').strip()] = ((g[0], g[1]), (g[2], g[3]))
    return protos, rows


def value(target, row, job, log_lines, table_text, entries, scoring_lines=None, scoring_job=None, seed=666):
    """The job's value dict(rule_a, as_scored, label, pkl, scoring) or dict(problem=...). `scoring_lines` is the log of the
    job that ran the eval-only scoring when that is not the training job itself (`scoring_job`)."""
    t = TARGETS[target]
    cfg_file = t['cfgs'][row]
    problems = []
    lg = parse_log(log_lines)
    if lg['cfg_file'] != cfg_file:
        problems.append('training log of %s is not train.py on %s (%s)' % (job, cfg_file, lg['cfg_file']))
    label = '%s_%s (job %s)' % (target, row, job)
    if not isinstance(entries, list) or len(entries) != 1:
        problems.append('rule-A JSON of %s holds %s entries, want 1' % (job, len(entries) if isinstance(entries, list) else
                                                                        'no list of'))
        return dict(problem='; '.join(problems))
    e_label, pkl, device, cone = entries[0]
    if e_label != label or device != t['device'] or cone is not t['cone']:
        problems.append('rule-A entry %s / device %s / cone %s, want %s / %s / %s' % (e_label, device, cone, label,
                                                                                    t['device'], t['cone']))
    rescored = target == 'P64' and (row != 'O' or pkl == scoring_pkl(row, job, seed))
    if rescored:
        want = scoring_pkl(row, job, seed)
        tag = scoring_tag(row, job, seed)
        tests = parse_log(scoring_lines)['tests'] if scoring_lines is not None else lg['tests']
        runs = [x for x in tests if x['eval_tag'] == tag]
        ck = '-%s/files/ckpt/checkpoint_epoch_%d.pth' % (lg['first_run'], EPOCH)
        if pkl != want:
            problems.append('rule-A result.pkl %s is not the scoring\'s %s' % (pkl, want))
        if len(runs) != 1 or runs[0]['cfg_file'] != t['scoring'] or not (runs[0]['ckpt'] or '').endswith(ck) \
                or lg['first_run'] is None:
            problems.append('scoring %s: want one test.py run on %s and checkpoint ...%s, log shows %s' % (
                tag, t['scoring'], ck, runs))
    else:
        tail = '-%s/files/eval/eval_with_train/epoch_%d/val/result.pkl' % (lg['first_run'], EPOCH)
        if lg['first_run'] is None or not pkl.endswith(tail):
            problems.append('rule-A result.pkl %s is not the in-run epoch-%d file of run %s' % (pkl, EPOCH, lg['first_run']))
    protos, rows = parse_table(table_text)
    if protos != ['as_scored', 'rule_A']:
        problems.append('rule-A table header %s, want as_scored rule_A' % protos)
    elif label not in rows:
        problems.append('rule-A table has no line %s (lines: %s)' % (label, list(rows)))
    if problems:
        return dict(problem='; '.join(problems))
    return dict(as_scored=rows[label][0], rule_a=rows[label][1], label=label, pkl=pkl, wandb=lg['first_run'],
                scoring='eval-only, job %s' % (scoring_job or job) if rescored else 'in-run')


def read(target, row, row_job, oracle_job, row_in, oracle_in):
    """row_in / oracle_in = (log lines, table text, JSON entries[, scoring job's log lines, scoring job])."""
    if target not in TARGETS:
        raise ValueError('no target %s (targets: %s)' % (target, ', '.join(TARGETS)))
    if row not in TARGETS[target]['cfgs']:
        raise ValueError('%s has no row %s' % (target, row))
    r = value(target, row, row_job, *row_in)
    o = value(target, 'O', oracle_job, *oracle_in)
    out = dict(target=target, row=row, row_job=row_job, oracle_job=oracle_job, row_value=r, oracle_value=o)
    if 'problem' in r or 'problem' in o:
        out['problem'] = '; '.join(x['problem'] for x in (r, o) if 'problem' in x)
    else:
        out['o_minus_row'] = (o['rule_a'][0] - r['rule_a'][0], o['rule_a'][1] - r['rule_a'][1])
    return out


def report(out):
    t = TARGETS[out['target']]
    R = out['row']
    if 'problem' in out:
        return 'item 98 %s row %s: PROBLEM %s (row job %s, oracle job %s)\n' % (t['name'], R, out['problem'], out['row_job'],
                                                                              out['oracle_job'])
    L = ['item 98 %s row %s: x4 IA-SSD %s (seed 666) against O %s, %s, epoch %d, Car AP_R40 IoU 0.7, rule A' % (
        t['name'], R, out['row_job'], out['oracle_job'], t['view'], EPOCH)]
    for name, v in (('%s %s' % (R, out['row_job']), out['row_value']), ('O %s' % out['oracle_job'], out['oracle_value'])):
        L.append('  %-9s BEV / 3D %.2f / %.2f (as scored %.2f / %.2f; W&B %s; %s)' % (
            name, v['rule_a'][0], v['rule_a'][1], v['as_scored'][0], v['as_scored'][1], v['wandb'], v['pkl']))
    o = out['oracle_value']
    if out['target'] == 'P64' and o.get('scoring', 'in-run') != 'in-run':
        L.append('  O\'s value is the eval-only re-scoring of its epoch-%d checkpoint (%s)' % (EPOCH, o['scoring']))
    if R == 'O':
        bar = GATE[out['target']]
        ok = o['rule_a'][0] >= bar[0] and o['rule_a'][1] >= bar[1]
        L.append('  gate: bar %.2f / %.2f: %s' % (bar[0], bar[1], 'PASSES' if ok else 'BELOW BAR'))
    else:
        L.append('  O - %s: %+.2f BEV / %+.2f 3D (one seed; no word)' % (R, out['o_minus_row'][0], out['o_minus_row'][1]))
    return '\n'.join(L) + '\n'


def log_path(job):
    """The job's one error log in tools/logs, or None."""
    err = sorted((TOOLS / 'logs').glob('error_%s_*.txt' % job))
    return err[0] if len(err) == 1 else None


def log_lines(job):
    p = log_path(job)
    if p is None:
        raise FileNotFoundError('no single tools/logs/error_%s_*.txt' % job)
    return open(p, errors='replace').read().replace('\r', '\n').split('\n')


def inputs(target, row, job, out_dir):
    """(training log lines, rule-A table, rule-A JSON, scoring job's log lines or None, scoring job or None)."""
    base = Path(out_dir) / ('item98_%s_%s' % (target, row))
    txt, js = base.with_suffix('.txt'), base.with_suffix('.json')
    side = Path(out_dir) / ('item98_%s_%s_scoring.json' % (target, row))
    sj = json.load(open(side)).get('scoring_job') if side.exists() else None
    s_lines = log_lines(sj) if sj and str(sj) != str(job) else None
    return (log_lines(job), txt.read_text() if txt.exists() else '', json.load(open(js)) if js.exists() else None,
            s_lines, str(sj) if sj else None)


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    target, row, row_job, oracle_job = argv[1:5]
    out_dir = argv[5] if len(argv) > 5 else '/home/koyama/data/item98'
    out = read(target, row, row_job, oracle_job, inputs(target, row, row_job, out_dir),
               inputs(target, 'O', oracle_job, out_dir))
    text = report(out)
    print(text, end='')
    if len(argv) > 5:
        d = Path(out_dir)
        (d / ('item98_%s_%s_read.txt' % (target, row))).write_text(text)
        (d / ('item98_%s_%s_read.json' % (target, row))).write_text(json.dumps(out, indent=1, default=str))
    return 1 if 'problem' in out else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
