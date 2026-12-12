"""Read the detection rows of the cross-task factor comparison on P1 (experiments_md episodes/20261212_03, step 3) and
set each detection term beside the segmentation term of the same factor and class (S3, seg_class_terms_v1.json). The
readings are those declared in the report before any detection number. ANALYSIS: target labels.

Rows (one seed): R_gt, a1, a2, b0, b1 train on PandarGT and are scored on PandarGT val; R_64, a3, a4 train on Pandar64
and are scored on Pandar64 val; both inside PandarGT's cone, rule A, BEV AP_R40. A detection term is reference - arm, the
same as the segmentation term (a1 / a2 against R_gt, b1 against b0, a3 / a4 against R_64). The gap of a direction is the
reference on its own val minus the other reference on that val (the cross evaluations).

Frames: 'labelled' (the 15 val sequences with point labels, 1,200 frames, the segmentation rows' val) is read; 'all'
(1,600) is shown beside it. Both come from the same predictions.

Checks before anything is read (the script stops otherwise):
  - each row's run directory holds its own config, a 115-epoch summary and one evaluation, at epoch 115;
  - the predictions are the val frames in the GT cache's order;
  - each reference's own-val evaluation job reproduces its in-run evaluation within SAME BEV AP on all frames, and its
    cross evaluation is the same checkpoint on the other sensor's val.

    python3 analysis/pcseg_xtask_read.py --job R_gt <id> ... --eval R_gt <own> <cross> --eval R_64 <own> <cross> \
        --out <json>                                                    # CPU, <worktree>/tools
A smoke gives --row ROW <W&B files dir> instead of --job and --epochs 1 (analysis/pcseg_xtask_smoke.sh).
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

ROWS = {'R_gt': ('p1x-gt', 1), 'a1': ('p1x-gt-a1-density', 1), 'a2': ('p1x-gt-a2-intensity', 1),
        'b0': ('p1x-gt-b0-identity', 1), 'b1': ('p1x-gt-b1-lines', 1),
        'R_64': ('p1x-64', 0), 'a3': ('p1x-64-a3-cone', 0), 'a4': ('p1x-64-a4-intensity', 0)}   # row: (config, val)
CROSS = {'R_gt': 'p1x-gt-on-64', 'R_64': 'p1x-64-on-gt'}                       # reference: its config on the other val
GAPS = {'P_s->P_f': ('R_gt', 'R_64'), 'P_f->P_s': ('R_64', 'R_gt')}           # direction: (own reference, other)
TERMS = {'a1': ('a1', 'R_gt', 'P_s->P_f'), 'a2': ('a2', 'R_gt', 'P_s->P_f'), 'b1': ('b1', 'b0', 'P_s->P_f'),
         'a3': ('a3', 'R_64', 'P_f->P_s'), 'a4': ('a4', 'R_64', 'P_f->P_s')}   # term: (arm, reference, direction)
CLASSES = {'Car': 'car', 'Pedestrian': 'pedestrian'}                         # detection class: segmentation class
FRAMES = ('labelled', 'all')
BAR = 2.0                    # AP; one detection run
SAME = 0.05                  # AP; a rescore on the same GPU generation
EPOCHS = 115
GT = '/home/koyama/code/ST3D/output/analysis/pandaset_val_gt_points_dev%d.pkl'
WORDS = {'cost': 'costs', 'gain': 'helps'}


def direction(term, readable):
    if not readable:
        return 'unreadable'
    return 'cost' if term > 0 else 'gain'


def category(det, seg):
    """det / seg: 'cost', 'gain' or 'unreadable'. The declared four categories, and the sign when both are read."""
    if det == seg == 'unreadable':
        return 'neither readable'
    if seg == 'unreadable':
        return 'detection only (%s)' % WORDS[det]
    if det == 'unreadable':
        return 'segmentation only (%s)' % WORDS[seg]
    if det == seg:
        return 'both (%s)' % WORDS[det]
    return 'both, opposite directions (detection %s, segmentation %s)' % (WORDS[det], WORDS[seg])


def read_terms(ap, seg):
    """ap: row -> class -> BEV AP on one frame set, cross included as '<ref>_cross'. seg: the S3 class-terms json.
    The detection gaps, the render loss and every term with its category."""
    gaps = {d: {c: ap[own][c] - ap[other + '_cross'][c] for c in CLASSES} for d, (own, other) in GAPS.items()}
    out = {'gaps': gaps, 'render_loss': {c: ap['R_gt'][c] - ap['b0'][c] for c in CLASSES}, 'terms': {}}
    for t, (arm, ref, d) in TERMS.items():
        out['terms'][t] = {}
        for c, sc in CLASSES.items():
            term = ap[ref][c] - ap[arm][c]
            s = seg['terms']['term_' + t][sc]
            det_dir, seg_dir = direction(term, abs(term) >= BAR), direction(s['mean'], s['summary']['readable'])
            out['terms'][t][c] = {
                'detection': {'term': term, 'share': term / gaps[d][c] if gaps[d][c] else None, 'direction': det_dir},
                'segmentation': {'term': s['mean'], 'values': s['values'], 'share': s['share'], 'direction': seg_dir},
                'category': category(det_dir, seg_dir)}
    return out


def run_dir(job, logs='logs'):
    text = ''.join(open(f, errors='ignore').read() for f in sorted(glob.glob('%s/*_%s_*.txt' % (logs, job))))
    runs = sorted(set(re.findall(r'Run data is saved locally in /storage/wandb/(run-[0-9_]+-[a-z0-9]+)', text)))
    if len(runs) != 1:
        raise RuntimeError('job %s: %d W&B runs in its log, expected 1: %s' % (job, len(runs), runs))
    if 'pcseg multi-task finished' not in text:
        raise RuntimeError('job %s did not finish' % job)
    return '/home/koyama/data/wandb/%s/files' % runs[0]


def check_row(row, files, epochs=EPOCHS):
    """The row's run directory: its own config, 115 epochs, one evaluation at epoch 115. Returns (result.pkl, summary)."""
    have = sorted(os.path.basename(f)[:-5] for f in glob.glob(files + '/p1x-*.yaml'))
    if have != [ROWS[row][0]]:
        raise RuntimeError('row %s is %s, but %s trained %s' % (row, ROWS[row][0], files, have))
    found = glob.glob(files + '/eval/epoch_*/result.pkl')
    summary = json.load(open(files + '/train_summary.json'))
    if len(found) != 1 or not found[0].endswith('epoch_%d/result.pkl' % epochs) or len(summary['epochs']) != epochs:
        raise RuntimeError('%s is not a full row: %s, %d epochs' % (files, found, len(summary['epochs'])))
    return found[0], summary


def check_eval(path, cfg, device, files, epochs=EPOCHS):
    """An evaluation job's arm: the named config on the named val, epoch 115, all frames, the row's checkpoint."""
    info = json.load(open(os.path.join(path, 'target', 'arm.json')))
    run = info['ckpt'].split('/ckpt/')[0].replace('/storage/', '/home/koyama/data/')
    if (info['arm'], info['cfg'], info['device'], info['epoch'], info['subset'], run) != \
            ('target', cfg, device, epochs, False, files):
        raise RuntimeError('%s is not %s on device %d at epoch %d of %s: %s' % (path, cfg, device, epochs, files, info))
    return os.path.join(path, 'target', 'result.pkl')


def frame_subsets(seq_of, labelled):
    """Positions of the val frames per frame set."""
    return {'labelled': [i for i, s in enumerate(seq_of) if s in labelled], 'all': list(range(len(seq_of)))}


def check_order(dets, gts, label):
    if len(dets) != len(gts) or any(d['frame_id'] != g['frame_idx'] for d, g in zip(dets, gts)):
        raise ValueError('%s: the predictions are not the val frames in order' % label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', nargs=2, action='append', default=[], metavar=('ROW', 'JOBID'))
    ap.add_argument('--row', nargs=2, action='append', default=[], metavar=('ROW', 'FILES'), help='smokes')
    ap.add_argument('--epochs', type=int, default=EPOCHS, help='smokes')
    ap.add_argument('--eval', nargs=3, action='append', default=[], metavar=('REF', 'OWN_DIR', 'CROSS_DIR'))
    ap.add_argument('--seg', default='/home/koyama/data/pcseg/xtask/seg_class_terms_v1.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = a.job or a.row
    if (a.job and a.row) or sorted(r for r, _ in rows) != sorted(ROWS) or sorted(r for r, _, _ in a.eval) != sorted(CROSS):
        raise SystemExit('give --job (or --row) for each of %s and --eval for each of %s' % (', '.join(ROWS),
                                                                                              ', '.join(CROSS)))
    seg = json.load(open(a.seg))
    os.chdir(TOOLS)
    from easydict import EasyDict
    import logging
    import pandaset_eval_protocols as P
    from kitti_eval_cpu import load_official_eval
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.pandaset.pandaset_dataset import PandasetDataset
    from pcseg.pandaset_seg import has_semseg

    official = load_official_eval()
    gts, sets = {}, {}
    for dev in (0, 1):
        cfg = EasyDict()
        cfg_from_yaml_file('cfgs/pcseg/xtask/p1x-64.yaml', cfg)
        cfg.DATA_CONFIG_TAR.LIDAR_DEVICE = dev
        log = logging.getLogger('xtask_read')
        log.addHandler(logging.NullHandler())
        ds = PandasetDataset(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, training=False, logger=log)
        gts[dev] = pickle.load(open(GT % dev, 'rb'))
        if len(gts[dev]) != len(ds.pandaset_infos) or \
                any(g['frame_idx'] != f['frame_idx'] for g, f in zip(gts[dev], ds.pandaset_infos)):
            raise ValueError('GT cache and infos out of order, device %d' % dev)
        seq_of = [str(i['sequence']).zfill(3) for i in ds.pandaset_infos]
        root = os.path.join(str(ds.root_path), 'dataset')
        sets[dev] = frame_subsets(seq_of, {s for s in set(seq_of) if has_semseg(root, s)})
        print('device %d: %s' % (dev, {k: len(v) for k, v in sets[dev].items()}), flush=True)
    if any(len(sets[d]['labelled']) != 1200 or len(sets[d]['all']) != 1600 for d in sets):
        raise RuntimeError('expected 1,200 labelled of 1,600 val frames')

    def score(dets, dev, frames):
        idx = sets[dev][frames]
        g, d = [gts[dev][i] for i in idx], [dets[i] for i in idx]
        return {c: [float(x) for x in P.score(g, d, True, 'rule_A', official, c)] for c in CLASSES}

    out = {'rows': {}, 'procedure': {}, 'readings': {}}
    files = {r: run_dir(j) for r, j in a.job} or {r: os.path.abspath(f) for r, f in a.row}
    preds = {}
    for r, job in rows:
        pkl, summary = check_row(r, files[r], a.epochs)
        preds[r] = (pickle.load(open(pkl, 'rb')), ROWS[r][1])
        out['rows'][r] = {'job': job if a.job else None, 'files': files[r],
                          'train_gpu_h': summary['train_s'] * summary['gpus'] / 3600}
    for r, own, cross in a.eval:
        dev = ROWS[r][1]
        own_d = pickle.load(open(check_eval(own, ROWS[r][0], dev, files[r], a.epochs), 'rb'))
        preds[r + '_own'] = (own_d, dev)
        preds[r + '_cross'] = (pickle.load(open(check_eval(cross, CROSS[r], 1 - dev, files[r], a.epochs), 'rb')),
                               1 - dev)
    for label, (dets, dev) in preds.items():
        check_order(dets, gts[dev], label)
    ap = {label: {f: score(dets, dev, f) for f in FRAMES} for label, (dets, dev) in preds.items()}
    for label in preds:
        print('%-10s' % label, '   '.join('%s: %s' % (f, '  '.join('%s %6.2f / %6.2f' % (c, *ap[label][f][c])
                                                                for c in CLASSES)) for f in FRAMES), flush=True)
    for r in ROWS:
        out['rows'][r]['ap'] = ap[r]
    for r in CROSS:
        out['rows'][r]['own_eval'], out['rows'][r]['cross'] = ap[r + '_own'], ap[r + '_cross']
        out['procedure'][r] = {c: ap[r + '_own']['all'][c][0] - ap[r]['all'][c][0] for c in CLASSES}
    print('own-val evaluation job - in-run evaluation, BEV:', json.dumps(out['procedure']))
    ok = all(abs(x) <= SAME for v in out['procedure'].values() for x in v.values())
    if ok:
        for f in FRAMES:
            bev = {k: {c: ap[k][f][c][0] for c in CLASSES} for k in ap}
            out['readings'][f] = read_terms(bev, seg)
        for t, v in out['readings']['labelled']['terms'].items():
            for c, x in v.items():
                print('%-3s %-10s detection %+6.2f  segmentation %+6.2f  %s%s' % (
                    t, c, x['detection']['term'], x['segmentation']['term'], x['category'],
                    '' if out['readings']['all']['terms'][t][c]['category'] == x['category']
                    else '   (all 1,600 frames: %s)' % out['readings']['all']['terms'][t][c]['category']))
    json.dump(out, open(a.out, 'w'), indent=1)
    if not ok:
        raise SystemExit('an evaluation job does not reproduce its in-run evaluation: not read')


if __name__ == '__main__':
    main()
