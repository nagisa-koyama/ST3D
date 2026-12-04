"""Item 96 (experiments_md 20261003_05 §5 item 96; the paper session, relaying its user 「2実施」, 2026-12-04): item 82
manifests for KITTI's third seed (668). Records only; no AP is computed here.

    python3 analysis/item96_manifests.py asscored OUT.json
        O / P / L / C1 at seed 668 as scored (item 91's rows 38091 / 38100 / 38102 and 32099), built from item 77's
        seed-667 KITTI entries with the job, W&B run and paths changed; recorded Car BEV / 3D from item 91's readings.
    python3 analysis/item96_manifests.py adabn JOB OUT.json
        The same rows under full AdaBN (item 42a's procedure), from the item 96 AdaBN job JOB: per tag its log block's
        Car BEV / 3D AP_R40 at IoU 0.7, moderate, and its result dir.

Run from ST3D/tools (host python is enough: json and text only).
"""
import copy
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
ITEM77 = '/home/koyama/data/item77/manifest.json'
ITEM91 = '/home/koyama/data/item91/item91_readings.json'
WANDB = Path('/home/koyama/data/wandb')
OUTPUT = Path('/home/koyama/code/ST3D/output')
KEYS = ('O', 'P', 'L', 'C1')
TAG = 'i96_K_%s_s668_%s'


def row_of(entry):
    return entry['row'].split()[0]


def base_entries(group):
    """item 77's seed-667 KITTI entries of O / P / L / C1 in `group` ('as_scored' rows or the 'adabn' block)."""
    m = json.load(open(ITEM77))
    E = m['entries'] if isinstance(m, dict) else m
    out = {}
    for e in E:
        if e.get('target') != 'KITTI' or int(e.get('seed', 0)) != 667:
            continue
        if (group == 'adabn') != (e.get('group') == 'adabn'):
            continue
        k = row_of(e)
        if k in KEYS:
            assert k not in out, ('duplicate', k, group)
            out[k] = e
    assert sorted(out) == sorted(KEYS), (group, sorted(out))
    return out


def run_dir(wandb_id):
    ds = sorted(WANDB.glob('run-*-%s' % wandb_id))
    assert len(ds) == 1, (wandb_id, ds)
    return ds[0]


def wandb_of_log(paths):
    for p in paths:
        for line in open(p, errors='replace'):
            m = re.search(r'run-\d{8}_\d{6}-([a-z0-9]{8})', line)
            if m:
                return m.group(1)
    raise AssertionError('no W&B run in %s' % paths)


def logs_of(job):
    logs = sorted(str(p) for p in (TOOLS / 'logs').glob('*_%s_*.txt' % job))
    assert any('/output_' in p for p in logs) and any('/error_' in p for p in logs), (job, logs)
    return logs


def asscored():
    r91 = json.load(open(ITEM91))
    base = base_entries('as_scored')
    out = []
    for k in KEYS:
        job = r91['jobs'][k]['668']
        car = r91['rows']['%s_s668' % k]['car']
        logs = logs_of(job)
        wid = wandb_of_log(logs)
        rd = run_dir(wid) / 'files' / 'eval' / 'eval_with_train' / 'epoch_152' / 'val'
        assert (rd / 'result.pkl').exists(), rd
        e = copy.deepcopy(base[k])
        e.update(seed=668, key=k, train_job=str(job), eval_job=str(job), train_wandb=wid, eval_wandb=wid, log_files=logs,
                 recorded_car_bev=round(car[0], 2), recorded_car_3d=round(car[1], 2),
                 recorded_where='%s (item 91 READ, T05 §5 item 91)' % ITEM91, result_pkl=str(rd / 'result.pkl'),
                 notes='KITTI val, moderate column, camera-FOV filter, in-run evaluation of the final epoch; item 96, built '
                       'from the seed-667 entry with the job, W&B run and paths changed')
        e['eval_id'] = dict(e['eval_id'], log_file=Path([p for p in logs if '/error_' in p][0]).name, block_start_line=None,
                            block_end_line=None, result_dir=str(rd),
                            checkpoint=str(run_dir(wid) / 'files' / 'ckpt' / 'checkpoint_epoch_152.pth'), extra_tag=None)
        e.pop('car_check', None)
        out.append(e)
    return out


def adabn_blocks(lines):
    """{tag: [car_bev, car_3d, wandb_id]} from the error log of an item 96 AdaBN job. adabn_eval.py logs its arguments
    (`eval_tag  <tag>`) at the start of each row, after wandb's `Run data is saved locally in .../run-<ts>-<id>`, and
    the official result after them; the first `Car AP_R40@0.70, 0.70, 0.70:` block after a tag is that row's."""
    res, tag, wid = {}, None, None
    for i, l in enumerate(lines):
        m = re.search(r'Run data is saved locally in \S*run-\d{8}_\d{6}-([a-z0-9]{8})', l)
        if m:
            wid, tag = m.group(1), None
            continue
        m = re.search(r'adabn_eval\.py \d+ +INFO\] +eval_tag +(\S+)\s*$', l)
        if m:
            tag = m.group(1)
            continue
        if tag and tag not in res and l.strip().endswith('Car AP_R40@0.70, 0.70, 0.70:') and i + 3 < len(lines):
            bev = float(lines[i + 2].split(':')[-1].split(',')[1])   # the moderate column
            d3 = float(lines[i + 3].split(':')[-1].split(',')[1])
            res[tag] = [bev, d3, wid]
    return res


def adabn(job):
    r91 = json.load(open(ITEM91))
    base = base_entries('adabn')
    logs = logs_of(job)
    err = [p for p in logs if '/error_' in p][0]
    blocks = adabn_blocks(open(err, errors='replace').read().replace('\r', '\n').split('\n'))
    out = []
    for k in KEYS:
        tj = r91['jobs'][k]['668']
        tag = TAG % (k, tj)
        assert tag in blocks, (tag, sorted(blocks))
        bev, d3, wid = blocks[tag]
        e = copy.deepcopy(base[k])
        cfg = e['eval_id']['cfg_file']
        rd = OUTPUT / Path(cfg).relative_to('cfgs').with_suffix('') / tag / 'eval' / 'epoch_152' / tag
        assert (rd / 'result.pkl').exists(), rd
        twid = wandb_of_log(logs_of(tj))
        e.update(seed=668, key=k, train_job=str(tj), eval_job=str(job), train_wandb=twid, eval_wandb=wid, log_files=logs,
                 recorded_car_bev=round(bev, 2), recorded_car_3d=round(d3, 2),
                 recorded_where='item 96 AdaBN job %s, block %s (moderate column)' % (job, tag),
                 result_pkl=str(rd / 'result.pkl'),
                 notes='full AdaBN as item 42a: every BN layer re-estimated on 1,000 unperturbed KITTI TRAIN frames '
                       '(analysis/adabn_eval.py --stats target), weights untouched; eval tag %s; item 96' % tag)
        e['eval_id'] = dict(e['eval_id'], log_file=Path([p for p in logs if '/error_' in p][0]).name, block_start_line=None,
                            block_end_line=None, result_dir=str(rd),
                            checkpoint=str(run_dir(twid) / 'files' / 'ckpt' / 'checkpoint_epoch_152.pth'), extra_tag=tag,
                            eval_tag=tag)
        e.pop('car_check', None)
        out.append(e)
    return out


def main(argv):
    if len(argv) == 3 and argv[1] == 'asscored':
        entries, what = asscored(), 'KITTI O / P / L / C1 at seed 668 as scored'
    elif len(argv) == 4 and argv[1] == 'adabn':
        entries, what = adabn(argv[2]), 'KITTI O / P / L / C1 at seed 668 under full AdaBN (job %s)' % argv[2]
    else:
        print(__doc__)
        return 2
    Path(argv[-1]).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(meta=dict(what='Item 96 (T05 §5 item 96): ' + what, built_by='analysis/item96_manifests.py'),
                   entries=entries), open(argv[-1], 'w'), indent=1)
    for e in entries:
        print(e['key'], e['seed'], e['train_job'], e['eval_job'], e['recorded_car_bev'], e['recorded_car_3d'], e['result_pkl'])
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
