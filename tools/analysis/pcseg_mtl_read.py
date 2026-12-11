"""Read the 2 x 2 multi-task rows per class (experiments_md episodes/20261211_01 §5; ANALYSIS of finished rows, reads
target labels). Pandar64 -> PandarGT, rule A inside PandarGT's 60 deg cone, AP_R40 BEV and 3D of Car (IoU 0.7),
Pedestrian and Cyclist (IoU 0.5), each from the stored predictions of the last epoch.

    python3 analysis/pcseg_mtl_read.py --job det_xyz <id> --job det_map <id> --job joint_xyz <id> \
        --job joint_map <id> --out <json>  # the rows, resolved from logs/ of this tree, then the declared reading
    python3 analysis/pcseg_mtl_read.py --pkl s666 <result.pkl> [...] --out <json>       # stored predictions, no reading
--pkl takes predictions made ON PandarGT: a Pandar64-trained detector evaluated on Pandar64 (32124's in-run result.pkl)
has the same frames and scores without an error, 10-20 AP too high.
CPU only, from <worktree>/tools.
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

CLASSES = ('Car', 'Pedestrian', 'Cyclist')
ROWS = {'det_xyz': 'p64-gt-det-xyz', 'det_map': 'p64-gt-det-map', 'joint_xyz': 'p64-gt-joint-xyz',
        'joint_map': 'p64-gt-joint-map'}                                                # row: its config
BAR = 2.0                    # AP; the repo's reading bar for one run
LATE = 58                    # first epoch (1-based) of the cosine's average, the schedule's second half


def reading(ap):
    """ap: row -> BEV AP of one class. The declared reading of that class."""
    gain_map, gain_xyz = ap['joint_map'] - ap['det_map'], ap['joint_xyz'] - ap['det_xyz']
    extra = gain_map - gain_xyz
    if gain_map <= -BAR:
        word = 'cost'
    elif gain_map < BAR:
        word = 'no sign'
    elif extra >= BAR:
        word = 'supports the hypothesis'
    else:
        word = 'joint training helps, intensity not shown to be the reason'
    return {'gain_with_intensity': gain_map, 'gain_without': gain_xyz, 'difference': extra, 'reading': word}


def run_dir(job, logs='logs'):
    """The W&B files directory of a finished multi-task job, from its own log."""
    text = ''.join(open(f, errors='ignore').read() for f in sorted(glob.glob('%s/*_%s_*.txt' % (logs, job))))
    runs = sorted(set(re.findall(r'Run data is saved locally in /storage/wandb/(run-[0-9_]+-[a-z0-9]+)', text)))
    if len(runs) != 1:
        raise RuntimeError('job %s: %d W&B runs in its log, expected 1: %s' % (job, len(runs), runs))
    if 'pcseg multi-task finished' not in text:
        raise RuntimeError('job %s did not finish' % job)
    return '/home/koyama/data/wandb/%s/files' % runs[0]


def check_config(row, files):
    """The run directory holds a copy of the config it trained: it must be the row's own."""
    have = sorted(os.path.basename(f)[:-5] for f in glob.glob(files + '/p64-gt-*.yaml'))
    if have != [ROWS[row]]:
        raise RuntimeError('row %s is %s, but %s trained %s' % (row, ROWS[row], files, have))


def late_cosine(epochs):
    rows = [e for e in epochs if e['epoch'] + 1 >= LATE and 'grad/cos' in e]
    if not rows:
        return None
    return {k: float(np.mean([e[k] for e in rows])) for k in rows[0] if k.startswith('grad/')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', nargs=2, action='append', default=[], metavar=('ROW', 'JOBID'))
    ap.add_argument('--pkl', nargs=2, action='append', default=[], metavar=('LABEL', 'RESULT_PKL'))
    ap.add_argument('--gt_cache', default='/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev1.pkl')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if bool(a.job) == bool(a.pkl) or (a.job and sorted(r for r, _ in a.job) != sorted(ROWS)):
        raise SystemExit('give --pkl, or --job for each of %s' % ', '.join(ROWS))
    os.chdir(TOOLS)
    import pandaset_eval_protocols as P
    from kitti_eval_cpu import load_official_eval
    from pcdet.datasets.pandaset.pandaset_dataset import fov_mask
    gts = pickle.load(open(a.gt_cache, 'rb'))
    official = load_official_eval()
    out = {'objects': {}, 'rows': {}}
    for cls in CLASSES:
        n, frames = 0, 0
        for f in gts:
            m = np.array([P.MAP.get(str(x)) == cls for x in f['gt_names']], bool) & (f['n_pts'] >= 1) \
                & (np.hypot(f['gt_boxes'][:, 0], f['gt_boxes'][:, 1]) <= P.RADIUS)
            k = int(fov_mask(f['gt_boxes'][m], 60.0, 0.0).sum()) if m.any() else 0
            n, frames = n + k, frames + (k > 0)
        out['objects'][cls] = {'boxes': n, 'frames': frames}
        print('%-10s %6d scored boxes in %d frames' % (cls, n, frames))
    sources = [(r, j, run_dir(j)) for r, j in a.job] or [(r, None, p) for r, p in a.pkl]
    for label, job, src in sources:
        row = {'source': src, 'job': job}
        if job:
            check_config(label, src)
            found = glob.glob(src + '/eval/epoch_*/result.pkl')
            if len(found) != 1:
                raise RuntimeError('%s: %d evaluations' % (src, len(found)))
            pkl, summary = found[0], json.load(open(src + '/train_summary.json'))
            if len(summary['epochs']) != 115 or not found[0].endswith('epoch_115/result.pkl'):
                raise RuntimeError('%s is not a full row' % src)
            row.update(late_gradients=late_cosine(summary['epochs']),
                       train_gpu_h=summary['train_s'] * summary['gpus'] / 3600,
                       seg={k: v for k, v in summary['final'].items() if k.startswith('seg_')})
        else:
            pkl = src
        dets = pickle.load(open(pkl, 'rb'))
        row['ap'] = {c: [float(x) for x in P.score(gts, dets, True, 'rule_A', official, c)] for c in CLASSES}
        out['rows'][label] = row
        print('%-12s' % label, '  '.join('%s %6.2f / %6.2f' % (c, *row['ap'][c]) for c in CLASSES),
              '' if not row.get('seg') else ' mIoU %.4f' % row['seg']['seg_cone/miou'], row.get('late_gradients') or '',
              flush=True)
    if a.job:
        out['readings'] = {c: reading({r: out['rows'][r]['ap'][c][0] for r in ROWS}) for c in CLASSES}
        for c, r in out['readings'].items():
            print('%-10s joint training %+.2f with intensity, %+.2f without, difference %+.2f: %s' % (c, *r.values()))
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
