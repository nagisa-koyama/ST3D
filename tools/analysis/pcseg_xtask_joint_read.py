"""Read the joint (J) and segmentation-only (S) twins of the cross-task factor rows on P1 (experiments_md
episodes/20261213_01) against the detection-only rows (D) of 20261212_03 step 3. The readings are those declared in the
report before any number of these rows. ANALYSIS: target labels.

Rows (one seed, 666): the eight rows of 20261212_03 (R_gt, a1, a2, b0, b1 on PandarGT; R_64, a3, a4 on Pandar64), each
trained twice more in the same network: J with detection + segmentation (p1x-*-joint.yaml), S with segmentation alone
(p1x-*-segonly.yaml). A term is reference - arm as in 20261212_03 (a1 / a2 against R_gt, b1 against b0, a3 / a4 against
R_64).

Scores:
  detection    J's predictions, rule A in PandarGT's cone, BEV AP_R40, Car and Pedestrian, on the 1,200 val frames with
               point labels (read) and all 1,600 (shown); D's from det_terms_s666.json (20261212_03).
  segmentation J's and S's in-run evaluation: point IoU inside PandarGT's cone ('seg_cone'), points inside the detection
               range and the voxel grid, classes car and pedestrian (read) and the mean over the classes with ground
               truth (shown). Only the 1,200 labelled frames carry labels.

Reading, per task, factor and class: delta = term(joint) - term(single task), the single task being D for detection
and S for segmentation. delta >= 2 (AP or IoU points): the term is larger under joint training; <= -2: smaller; else no
change shown. Listed, not read: the categories of 20261212_03 inside each model pair (D with S, J with itself, one run
each, |term| >= 2 for both tasks), the gaps and shares, and joint training's own effect on every row (J - D, J - S).

Checks before anything is read (the script stops otherwise):
  - each row's run directory holds its own config, a 115-epoch summary and one evaluation at epoch 115, with points
    scored for the segmentation (20261211_01 §8: a joint row once returned an empty segmentation score);
  - J's predictions are the val frames in the GT cache's order;
  - each reference's own-val evaluation repeats its in-run evaluation within 0.05 BEV AP (J, all frames) and 0.05
    IoU points (J and S, car, pedestrian and the mean), and its cross evaluation is the same checkpoint on the other
    sensor's val;
  - except for a reference given with --lost: its checkpoint was lost, so it has neither evaluation. Its in-run
    evaluation is read like any other row's, and the gaps that need its cross score stay empty (J R_64, job 40256,
    lost to the full /home quota on 2026-12-17; the user chose this on 12-18, before any number was read, 20261213_01
    §3, §6.1);
  - the D file is 20261212_03's reading, which passed its own checks.

    python3 analysis/pcseg_xtask_joint_read.py --job J R_gt <id> ... --job S a4 <id> \
        --eval J R_gt <own> <cross> ... --lost J R_64 \
        --det /home/koyama/data/pcseg/xtask/det_terms_s666.json --out <json>
A smoke gives --row GROUP ROW <W&B files dir> instead of --job and --epochs 1.
A reference row's job holds three W&B runs (training, then its own-val and cross evaluations, which the submitter runs
in the same job): --job resolves it to the training run.
"""
import argparse
import glob
import json
import math
import os
import pickle
import re
import sys

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.dirname(TOOLS))
import _init_path  # noqa: F401,E402

import pcseg_xtask_read as X  # noqa: E402

GROUPS = {'J': 'joint', 'S': 'segonly'}
CROSS = {('J', 'R_gt'): 'p1x-gt-joint-on-64', ('J', 'R_64'): 'p1x-64-joint-on-gt',
         ('S', 'R_gt'): 'p1x-gt-segonly-on-64', ('S', 'R_64'): 'p1x-64-segonly-on-gt'}
SEG = {'Car': 'car', 'Pedestrian': 'pedestrian', 'mean': None}      # read: Car, Pedestrian; shown: mean
READ = ('Car', 'Pedestrian')
BAR = X.BAR                  # AP or IoU points, one run per term
SAME = X.SAME                # BEV AP, and IoU points for the segmentation rescore
EPOCHS = X.EPOCHS
DET_FILE = '/home/koyama/data/pcseg/xtask/det_terms_s666.json'
WANDB = '/home/koyama/data/wandb'


def cfg_name(group, row):
    return X.ROWS[row][0] + '-' + GROUPS[group]


def train_run_dir(job, logs='logs', root=WANDB):
    """The W&B files dir of the job's training run. X.run_dir wants one W&B run per job and refuses a reference row's
    job, whose log also holds the two evaluation runs; only the training run writes train_summary.json."""
    text = ''.join(open(f, errors='ignore').read() for f in sorted(glob.glob('%s/*_%s_*.txt' % (logs, job))))
    runs = sorted(set(re.findall(r'Run data is saved locally in /storage/wandb/(run-[0-9_]+-[a-z0-9]+)', text)))
    train = [r for r in runs if os.path.exists(os.path.join(root, r, 'files', 'train_summary.json'))]
    if len(train) != 1:
        raise RuntimeError('job %s: %d training runs among its W&B runs %s, expected 1' % (job, len(train), runs))
    if 'pcseg multi-task finished' not in text:
        raise RuntimeError('job %s did not finish' % job)
    return os.path.join(root, train[0], 'files')


def check_args(rows, evals, lost):
    """Every group and row once; an evaluation pair for every reference except the lost ones, which must be
    references."""
    want = sorted((g, r) for g in GROUPS for r in X.ROWS)
    if sorted(rows) != want:
        raise SystemExit('give --job (or --row) for each group J, S and row %s' % ', '.join(X.ROWS))
    if len(set(lost)) != len(lost) or not set(lost) <= set(CROSS):
        raise SystemExit('--lost names references, each once: %s' % sorted(CROSS))
    if sorted(evals) != sorted(set(CROSS) - set(lost)):
        raise SystemExit('give --eval for each of %s that is not --lost' % sorted(CROSS))


def seg_scores(path):
    """IoU points inside PandarGT's cone from an evaluation's metrics.json."""
    m = json.load(open(path))
    if not m.get('seg_cone/points', 0) > 0:
        raise RuntimeError('%s scored no segmentation point' % path)
    out = {c: 100.0 * m['seg_cone/iou/' + n] if n else 100.0 * m['seg_cone/miou'] for c, n in SEG.items()}
    if not all(math.isfinite(v) for v in out.values()):
        raise RuntimeError('%s: %s' % (path, out))
    return out


def check_row(group, row, files, epochs=EPOCHS):
    """The row's run directory: its own config, `epochs` epochs, one evaluation at the last. Returns (eval dir, summary)."""
    have = sorted(os.path.basename(f)[:-5] for f in glob.glob(files + '/p1x-*.yaml'))
    if have != [cfg_name(group, row)]:
        raise RuntimeError('row %s/%s is %s, but %s trained %s' % (group, row, cfg_name(group, row), files, have))
    found = glob.glob(files + '/eval/epoch_*')
    summary = json.load(open(files + '/train_summary.json'))
    if len(found) != 1 or not found[0].endswith('/epoch_%d' % epochs) or len(summary['epochs']) != epochs:
        raise RuntimeError('%s is not a full row: %s, %d epochs' % (files, found, len(summary['epochs'])))
    need = ['metrics.json'] + (['result.pkl'] if group == 'J' else [])
    missing = [n for n in need if not os.path.exists(os.path.join(found[0], n))]
    if missing:
        raise RuntimeError('%s lacks %s' % (found[0], missing))
    return found[0], summary


def check_eval(path, cfg, device, files, epochs=EPOCHS):
    """An evaluation job's arm: the named config on the named val, the last epoch, all frames, the row's checkpoint."""
    info = json.load(open(os.path.join(path, 'target', 'arm.json')))
    run = info['ckpt'].split('/ckpt/')[0].replace('/storage/', '/home/koyama/data/')
    if (info['arm'], info['cfg'], info['device'], info['epoch'], info['subset'], run) != \
            ('target', cfg, device, epochs, False, files):
        raise RuntimeError('%s is not %s on device %d at epoch %d of %s: %s' % (path, cfg, device, epochs, files, info))
    return os.path.join(path, 'target')


def change(delta):
    if delta >= BAR:
        return 'larger under joint training'
    if delta <= -BAR:
        return 'smaller under joint training'
    return 'no change shown'


def _dir(term):
    return X.direction(term, abs(term) >= BAR)


def read(det, seg):
    """det: model ('D', 'J') -> label -> class -> BEV AP on one frame set; seg: model ('S', 'J') -> label -> class ->
    IoU points. Labels are the rows and '<ref>_cross'; a lost reference has no '<ref>_cross', and the gaps that need
    it are None. Gaps, terms, their changes, the listed categories and the own effect of joint training on every row."""
    vals = {'detection': det, 'segmentation': seg}
    single = {'detection': 'D', 'segmentation': 'S'}
    classes = {'detection': READ, 'segmentation': tuple(SEG)}
    out = {'gaps': {}, 'terms': {}, 'own_effect': {}}
    for task, by_model in vals.items():
        out['gaps'][task] = {m: {d: {c: v[own][c] - v[other + '_cross'][c] if other + '_cross' in v else None
                                     for c in classes[task]}
                                 for d, (own, other) in X.GAPS.items()} for m, v in by_model.items()}
    for t, (arm, ref, d) in X.TERMS.items():
        out['terms'][t] = {}
        for c in SEG:
            cell = {}
            for task, by_model in vals.items():
                if c not in classes[task]:
                    continue
                s, j = (by_model[m][ref][c] - by_model[m][arm][c] for m in (single[task], 'J'))
                gap = out['gaps'][task]['J'][d][c]
                cell[task] = {'single': s, 'joint': j, 'delta': j - s, 'change': change(j - s),
                              'joint_share': j / gap if gap is not None and gap != 0 else None}
            if c in READ:
                cell['categories'] = {
                    'single (D, S)': X.category(_dir(cell['detection']['single']), _dir(cell['segmentation']['single'])),
                    'joint (J)': X.category(_dir(cell['detection']['joint']), _dir(cell['segmentation']['joint']))}
            out['terms'][t][c] = cell
    for r in X.ROWS:
        out['own_effect'][r] = {'detection': {c: det['J'][r][c] - det['D'][r][c] for c in READ},
                                'segmentation': {c: seg['J'][r][c] - seg['S'][r][c] for c in SEG}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', nargs=3, action='append', default=[], metavar=('GROUP', 'ROW', 'JOBID'))
    ap.add_argument('--row', nargs=3, action='append', default=[], metavar=('GROUP', 'ROW', 'FILES'), help='smokes')
    ap.add_argument('--epochs', type=int, default=EPOCHS, help='smokes')
    ap.add_argument('--eval', nargs=4, action='append', default=[], metavar=('GROUP', 'REF', 'OWN_DIR', 'CROSS_DIR'))
    ap.add_argument('--lost', nargs=2, action='append', default=[], metavar=('GROUP', 'REF'),
                    help='a reference whose checkpoint was lost: no evaluation pair, its gaps stay empty')
    ap.add_argument('--det', default=DET_FILE)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = a.job or a.row
    if a.job and a.row:
        raise SystemExit('give --job or --row, not both')
    lost = [tuple(x) for x in a.lost]
    check_args([(g, r) for g, r, _ in rows], [(g, r) for g, r, _, _ in a.eval], lost)
    D = json.load(open(a.det))
    if 'labelled' not in D.get('readings', {}) or sorted(D['rows']) != sorted(X.ROWS):
        raise SystemExit('%s is not a finished reading of 20261212_03 step 3' % a.det)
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
        log = logging.getLogger('xtask_joint_read')
        log.addHandler(logging.NullHandler())
        ds = PandasetDataset(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, training=False, logger=log)
        gts[dev] = pickle.load(open(X.GT % dev, 'rb'))
        if len(gts[dev]) != len(ds.pandaset_infos) or \
                any(g['frame_idx'] != f['frame_idx'] for g, f in zip(gts[dev], ds.pandaset_infos)):
            raise ValueError('GT cache and infos out of order, device %d' % dev)
        seq_of = [str(i['sequence']).zfill(3) for i in ds.pandaset_infos]
        root = os.path.join(str(ds.root_path), 'dataset')
        sets[dev] = X.frame_subsets(seq_of, {s for s in set(seq_of) if has_semseg(root, s)})
    if any(len(sets[d]['labelled']) != 1200 or len(sets[d]['all']) != 1600 for d in sets):
        raise RuntimeError('expected 1,200 labelled of 1,600 val frames')

    def score(dets, dev, frames):
        idx = sets[dev][frames]
        g, d = [gts[dev][i] for i in idx], [dets[i] for i in idx]
        return {c: [float(x) for x in P.score(g, d, True, 'rule_A', official, c)] for c in READ}

    files = {(g, r): train_run_dir(j) for g, r, j in a.job} or {(g, r): os.path.abspath(f) for g, r, f in a.row}
    out = {'rows': {g: {} for g in GROUPS}, 'procedure': {}, 'lost': ['%s/%s' % x for x in lost], 'readings': {}}
    preds, segs = {}, {}
    for g, r, job in rows:
        d, summary = check_row(g, r, files[(g, r)], a.epochs)
        segs[(g, r)] = seg_scores(os.path.join(d, 'metrics.json'))
        if g == 'J':
            preds[r] = (pickle.load(open(os.path.join(d, 'result.pkl'), 'rb')), X.ROWS[r][1])
        out['rows'][g][r] = {'job': job if a.job else None, 'files': files[(g, r)], 'seg': segs[(g, r)],
                             'train_gpu_h': summary['train_s'] * summary['gpus'] / 3600}
    for g, r, own, cross in a.eval:
        dev = X.ROWS[r][1]
        own_d = check_eval(own, cfg_name(g, r), dev, files[(g, r)], a.epochs)
        cross_d = check_eval(cross, CROSS[(g, r)], 1 - dev, files[(g, r)], a.epochs)
        segs[(g, r + '_own')] = seg_scores(os.path.join(own_d, 'metrics.json'))
        segs[(g, r + '_cross')] = seg_scores(os.path.join(cross_d, 'metrics.json'))
        if g == 'J':
            preds[r + '_own'] = (pickle.load(open(os.path.join(own_d, 'result.pkl'), 'rb')), dev)
            preds[r + '_cross'] = (pickle.load(open(os.path.join(cross_d, 'result.pkl'), 'rb')), 1 - dev)
    for label, (dets, dev) in preds.items():
        X.check_order(dets, gts[dev], label)
    ap_j = {label: {f: score(dets, dev, f) for f in X.FRAMES} for label, (dets, dev) in preds.items()}
    for r in X.ROWS:
        out['rows']['J'][r]['ap'] = ap_j[r]
    for g, r in CROSS:
        if (g, r) in lost:
            continue
        p = {'seg': {c: segs[(g, r + '_own')][c] - segs[(g, r)][c] for c in SEG}}
        out['rows'][g][r]['seg_own_eval'], out['rows'][g][r]['seg_cross'] = segs[(g, r + '_own')], segs[(g, r + '_cross')]
        if g == 'J':
            p['det'] = {c: ap_j[r + '_own']['all'][c][0] - ap_j[r]['all'][c][0] for c in READ}
            out['rows'][g][r]['ap_own_eval'], out['rows'][g][r]['ap_cross'] = ap_j[r + '_own'], ap_j[r + '_cross']
        out['procedure']['%s/%s' % (g, r)] = p
    print('own-val evaluation job - in-run evaluation:', json.dumps(out['procedure']),
          '; lost, not checked: %s' % (out['lost'] or 'none'))
    ok = all(abs(x) <= SAME for p in out['procedure'].values() for v in p.values() for x in v.values())
    for g in GROUPS:
        for r in X.ROWS:
            print('%s %-5s seg %s%s' % (g, r, '  '.join('%s %6.2f' % (c, v) for c, v in segs[(g, r)].items()),
                                        '' if g == 'S' else '   det ' + '  '.join(
                                            '%s %6.2f' % (c, ap_j[r]['labelled'][c][0]) for c in READ)), flush=True)
    if ok:
        for f in X.FRAMES:
            det = {'D': {r: {c: D['rows'][r]['ap'][f][c][0] for c in READ} for r in X.ROWS},
                   'J': {r: {c: ap_j[r][f][c][0] for c in READ} for r in X.ROWS}}
            for ref in ('R_gt', 'R_64'):
                det['D'][ref + '_cross'] = {c: D['rows'][ref]['cross'][f][c][0] for c in READ}
                if ('J', ref) not in lost:
                    det['J'][ref + '_cross'] = {c: ap_j[ref + '_cross'][f][c][0] for c in READ}
            seg = {g: dict({r: segs[(g, r)] for r in X.ROWS},
                           **{ref + '_cross': segs[(g, ref + '_cross')] for ref in ('R_gt', 'R_64')
                              if (g, ref) not in lost})
                   for g in ('S', 'J')}
            out['readings'][f] = read(det, seg)
        for t, v in out['readings']['labelled']['terms'].items():
            for c in READ:
                x = v[c]
                print('%-3s %-10s detection D %+6.2f J %+6.2f -> %-28s segmentation S %+6.2f J %+6.2f -> %s%s' % (
                    t, c, x['detection']['single'], x['detection']['joint'], x['detection']['change'],
                    x['segmentation']['single'], x['segmentation']['joint'], x['segmentation']['change'],
                    '' if out['readings']['all']['terms'][t][c]['detection']['change'] == x['detection']['change']
                    else '   (all 1,600 frames, detection: %s)'
                    % out['readings']['all']['terms'][t][c]['detection']['change']))
    json.dump(out, open(a.out, 'w'), indent=1)
    if not ok:
        raise SystemExit('an evaluation job does not reproduce its in-run evaluation: not read')


if __name__ == '__main__':
    main()
