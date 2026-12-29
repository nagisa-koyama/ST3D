"""Item 119: stored BN statistics against statistics re-estimated on the target, per layer (T05 §5 item 119).

No GPU and no new pass. Item 42a's AdaBN scorings (and item 96's at KITTI seed 668) wrote, next to each result,
`bn_gap.json`: for each of CenterPoint's 34 BN layers, the stored running statistics (mu_s, sigma_s) against those
re-estimated on 1,000 strided target TRAIN clouds, no labels (mu_t, sigma_t), as two means over the channels
(pcdet/utils/adabn_utils.py `bn_gap`, unchanged since cb91049, 2026-10-04):

    mean_shift   = mean_c |mu_t - mu_s| / sigma_s
    log_sd_ratio = mean_c |log(sigma_t / sigma_s)|      (= half of mean_c |log(var_t / var_s)|)

This script collects those files for the oracle O, the lattice run P (h^lat), the equal-density run L (h^eq) and the
density run C1 (h^den, beside), checks that each file comes from the declared job's checkpoint under full AdaBN, and
writes per-layer CSVs and per-detector summaries. ANALYSIS: no AP is read, no label is used.

    python analysis/item119_bn_mismatch.py [--out /home/koyama/data/item119]
    python analysis/item119_bn_mismatch.py --rows lyft64      (item 119b: Lyft-64, out /home/koyama/data/item119/lyft64)
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

ST3D_TOOLS = '/home/koyama/code/ST3D/tools'
OUTPUT_ROOT = '/home/koyama/code/ST3D/output'
N_LAYERS = 34

# (target letter, dataset class in the AdaBN log, detector, seed, job, tag prefix). Tags as item 42a / item 96 wrote them.
TARGETS = {'K': ('KITTI', 'KittiDataset'), 'W': ('Waymo', 'WaymoDataset'), 'P': ('PandaSet-64', 'PandasetDataset'),
           'L': ('Lyft-40', 'LyftDataset'), 'Y': ('Lyft-64', 'LyftDataset')}
ROWS = [
    ('K', 'O', 666, 26843, 'i42a'), ('K', 'O', 667, 31817, 'i42a'), ('K', 'O', 668, 38091, 'i96'),
    ('K', 'P', 666, 32283, 'i42a'), ('K', 'P', 667, 32284, 'i42a'), ('K', 'P', 668, 38100, 'i96'),
    ('K', 'L', 666, 32289, 'i42a'), ('K', 'L', 667, 32290, 'i42a'), ('K', 'L', 668, 38102, 'i96'),
    ('K', 'C1', 666, 31414, 'i42a'), ('K', 'C1', 667, 31948, 'i42a'), ('K', 'C1', 668, 32099, 'i96'),
    ('W', 'O', 666, 31624, 'i42a'), ('W', 'O', 667, 31811, 'i42a'),
    ('W', 'P', 666, 27807, 'i42a'), ('W', 'P', 667, 27840, 'i42a'),
    ('W', 'L', 666, 31823, 'i42a'), ('W', 'L', 667, 31824, 'i42a'),
    ('W', 'C1', 666, 27850, 'i42a'), ('W', 'C1', 667, 28278, 'i42a'),
    ('P', 'O', 666, 26389, 'i42a'), ('P', 'O', 667, 32124, 'i42a'),
    ('P', 'P', 666, 28034, 'i42a'), ('P', 'P', 667, 28279, 'i42a'),
    ('P', 'L', 666, 31539, 'i42a'), ('P', 'L', 667, 31550, 'i42a'),
    ('P', 'C1', 666, 28041, 'i42a'), ('P', 'C1', 667, 28280, 'i42a'),
    ('L', 'O', 666, 31978, 'i42a'), ('L', 'O', 667, 32128, 'i42a'),
    ('L', 'P', 666, 30312, 'i42a'), ('L', 'P', 667, 30363, 'i42a'),
    ('L', 'L', 666, 32273, 'i42a'), ('L', 'L', 667, 32274, 'i42a'),
    ('L', 'C1', 666, 30313, 'i42a'), ('L', 'C1', 667, 30364, 'i42a'),
]
PRIMARY = ('K', 666)  # the paper session's request: one target, seed 666

# Item 119b (T05 §5 item 119b): Lyft-64. Tags as item 100 part Y (O, C1; job 38423) and item 121's scorings (P, L) wrote
# them, so each row names its tag. The statistics must come from Lyft-64's TRAIN split (3,402 frames), not all of Lyft.
ROWS_L64 = [
    ('Y', 'O', 666, 31976, 'i100_Y_O_s666_31976'), ('Y', 'O', 667, 32126, 'i100_Y_O_s667_32126'),
    ('Y', 'P', 666, 39935, 'i121_p_s666_39935_ada'), ('Y', 'P', 667, 39939, 'i121_p_s667_39939_ada'),
    ('Y', 'L', 666, 39937, 'i121_l_s666_39937_ada'), ('Y', 'L', 667, 39941, 'i121_l_s667_39941_ada'),
    ('Y', 'C1', 666, 31977, 'i100_Y_C1_s666_31977'), ('Y', 'C1', 667, 32350, 'i100_Y_C1_s667_32350'),
]
SPLIT_FRAMES = {'Y': 3402}

# Item 133 FE (g) (T05 §5 item 133 FE, design fixed 2026-12-19 14:55 JST): KITTI's O / P / L / C1 trained and scored inside the
# camera's field of view (item 133 F), full AdaBN on 1,000 strided cropped TRAIN frames (jobs 40951 / 40952 / 41027). The job
# is the TRAINING job (the checkpoint check); the tag is the AdaBN run's.
F_TRAIN_JOBS = {('O', 666): 40943, ('P', 666): 40944, ('L', 666): 40945, ('C1', 666): 40946,
                ('O', 667): 40947, ('P', 667): 40948, ('L', 667): 40949, ('C1', 667): 40950,
                ('O', 668): 41023, ('P', 668): 41024, ('L', 668): 41025, ('C1', 668): 41026}
ROWS_I133F = [('K', det, seed, F_TRAIN_JOBS[(det, seed)], f'i133F_{det}_s{seed}_adabn')
              for seed in (666, 667, 668) for det in ('O', 'P', 'L', 'C1')]
ROW_SETS = {'item119': dict(rows='ROWS', primary=('K', 666), out='/home/koyama/data/item119', tagged=False),
            'lyft64': dict(rows='ROWS_L64', primary=('Y', 666), out='/home/koyama/data/item119/lyft64', tagged=True),
            'item133F': dict(rows='ROWS_I133F', primary=('K', 666), out='/home/koyama/data/item133/FE/bnstats', tagged=True)}


def tag_of(t, det, seed, job, prefix):
    return f'{prefix}_{t}_{det}_s{seed}_{job}'


def find_gap(tag, root=OUTPUT_ROOT):
    hits = sorted(glob.glob(os.path.join(root, '**', tag, 'eval', 'epoch_*', tag, 'bn_gap.json'), recursive=True))
    return hits


def run_dir_of_job(job, logs=os.path.join(ST3D_TOOLS, 'logs')):
    """The job's own W&B run dir name, as analysis/ckpt_of_job.sh resolves it (first 'Run data is saved' line)."""
    for log in sorted(glob.glob(os.path.join(logs, f'error_{job}_*.txt'))):
        text = open(log, errors='replace').read().replace('\r', '\n')
        m = re.search(r'Run data is saved locally in /storage/wandb/(run-[0-9_]+-[a-z0-9]+)', text)
        if m:
            return m.group(1)
    return None


def parse_adabn_log(text):
    """Header fields of an adabn_eval.py log and its statistics line."""
    out = {}
    for key in ('ckpt', 'stats', 'stats_frames', 'mix', 'layers'):
        m = re.search(r'adabn_eval\.py \d+ +INFO\]  ' + key + r' +(\S+)', text)
        out[key] = m.group(1) if m else None
    m = re.search(r'\[adabn\] statistics from (\d+) of (\d+) train frames of (\w+)', text)
    out['frames'], out['split_frames'], out['dataset'] = (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (None,) * 3
    return out


def check_row(gap, log_fields, run_dir, dataset):
    """Procedure checks of one file; returns a list of problems (empty = pass)."""
    bad = []
    if len(gap.get('per_layer', {})) != N_LAYERS:
        bad.append(f'{len(gap.get("per_layer", {}))} BN layers, expected {N_LAYERS}')
    if log_fields.get('stats') != 'target':
        bad.append(f'stats {log_fields.get("stats")}, expected target')
    if log_fields.get('mix') not in ('1.0', '1'):
        bad.append(f'mix {log_fields.get("mix")}, expected 1.0')
    if log_fields.get('layers') not in ('None', None):
        bad.append(f'layer filter {log_fields.get("layers")}, expected none (all layers)')
    if run_dir is None:
        bad.append('the job\'s W&B run dir was not found in its log')
    elif not log_fields.get('ckpt') or f'/{run_dir}/' not in log_fields['ckpt']:
        bad.append(f'checkpoint {log_fields.get("ckpt")} is not from {run_dir}')
    if log_fields.get('dataset') != dataset:
        bad.append(f'statistics from {log_fields.get("dataset")}, expected {dataset}')
    if gap.get('frames') != log_fields.get('frames'):
        bad.append(f'frames {gap.get("frames")} in bn_gap.json, {log_fields.get("frames")} in the log')
    return bad


def summarise(per_layer):
    names = list(per_layer)
    ms = [per_layer[n]['mean_shift'] for n in names]
    lv = [per_layer[n]['log_sd_ratio'] for n in names]
    groups = {}
    for n in names:
        groups.setdefault(n.split('.')[0], []).append(n)
    s = dict(M=sum(ms) / len(ms), V=sum(lv) / len(lv), first_M=ms[0], first_V=lv[0], first=names[0])
    for g, ns in groups.items():
        s[f'M_{g}'] = sum(per_layer[n]['mean_shift'] for n in ns) / len(ns)
        s[f'V_{g}'] = sum(per_layer[n]['log_sd_ratio'] for n in ns) / len(ns)
    return s


def compare(p, l):
    """'P>L' if P is above L on both M and V, 'L>P' if below on both, else 'mixed'."""
    if p['M'] > l['M'] and p['V'] > l['V']:
        return 'P>L'
    if p['M'] < l['M'] and p['V'] < l['V']:
        return 'L>P'
    return 'mixed'


def orders(summ, targets=None):
    """Per target: the P-against-L comparison at each seed with both rows read, and the word over the seeds."""
    out = {}
    for t in (targets if targets is not None else [t for t in TARGETS if t != 'Y']):
        seeds = sorted({s for (tt, d, s) in summ if tt == t})
        per = {s: compare(summ[(t, 'P', s)], summ[(t, 'L', s)]) for s in seeds
               if (t, 'P', s) in summ and (t, 'L', s) in summ}
        vals = set(per.values())
        if not per:
            word = 'not read'
        elif vals == {'P>L'}:
            word = 'P further from the target than L at every seed'
        elif vals == {'L>P'}:
            word = 'L further from the target than P at every seed'
        else:
            word = 'not the same at every seed'
        out[t] = dict(per_seed=per, word=word)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='default: the row set\'s directory')
    ap.add_argument('--rows', choices=sorted(ROW_SETS), default='item119')
    ap.add_argument('--root', default=OUTPUT_ROOT)
    ap.add_argument('--logs', default=os.path.join(ST3D_TOOLS, 'logs'))
    a = ap.parse_args(argv)
    rs = ROW_SETS[a.rows]
    rows = globals()[rs['rows']]
    a.out = a.out or rs['out']
    os.makedirs(a.out, exist_ok=True)
    rep = []
    summ, layers, problems = {}, {}, {}
    for t, det, seed, job, prefix in rows:
        tag = prefix if rs['tagged'] else tag_of(t, det, seed, job, prefix)
        key = (t, det, seed)
        hits = find_gap(tag, a.root)
        if len(hits) != 1:
            problems[key] = [f'{len(hits)} bn_gap.json files for {tag}']
            continue
        gap = json.load(open(hits[0]))
        logs = sorted(glob.glob(os.path.join(os.path.dirname(hits[0]), 'log_adabn_*.txt')))
        fields = parse_adabn_log(open(logs[-1], errors='replace').read()) if logs else {}
        bad = check_row(gap, fields, run_dir_of_job(job, a.logs), TARGETS[t][1])
        if t in SPLIT_FRAMES and logs and fields.get('split_frames') != SPLIT_FRAMES[t]:
            bad.append(f'statistics split of {fields.get("split_frames")} frames, expected {SPLIT_FRAMES[t]}')
        if not logs:
            bad.insert(0, 'no log_adabn_*.txt beside bn_gap.json')
        if bad:
            problems[key] = bad
            continue
        layers[key] = gap['per_layer']
        summ[key] = dict(summarise(gap['per_layer']), job=job, frames=fields['frames'],
                         split_frames=fields['split_frames'], file=hits[0])

    with open(os.path.join(a.out, 'item119_per_layer.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['target', 'detector', 'seed', 'job', 'layer_index', 'layer', 'channels', 'mean_shift',
                    'log_sd_ratio', 'max_abs_log_sd_ratio', 'frac_sd_collapse'])
        for (t, det, seed), pl in layers.items():
            for i, (n, g) in enumerate(pl.items()):
                w.writerow([TARGETS[t][0], det, seed, summ[(t, det, seed)]['job'], i + 1, n, g['channels'],
                            f'{g["mean_shift"]:.6f}', f'{g["log_sd_ratio"]:.6f}', f'{g["max_abs_log_sd_ratio"]:.6f}',
                            f'{g["frac_sd_collapse"]:.6f}'])
    # The request's table: 34 layers x O, P, L (C1 beside) at the primary target and seed.
    t0, s0 = rs['primary']
    dets = [d for d in ('O', 'P', 'L', 'C1') if (t0, d, s0) in layers]
    with open(os.path.join(a.out, f'item119_{TARGETS[t0][0]}_s{s0}_34x3.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer_index', 'layer', 'channels'] + [f'{m}_{d}' for d in dets for m in ('mean_shift', 'log_sd_ratio')])
        if dets:
            names = list(layers[(t0, dets[0], s0)])
            for i, n in enumerate(names):
                w.writerow([i + 1, n, layers[(t0, dets[0], s0)][n]['channels']] +
                           [f'{layers[(t0, d, s0)][n][m]:.6f}' for d in dets for m in ('mean_shift', 'log_sd_ratio')])

    rep.append({'lyft64': 'item 119b (Lyft-64)', 'item133F': 'item 133 FE (g), KITTI cropped to the camera FOV'}.get(a.rows, 'item 119')
               + ': stored BN statistics against target re-estimates (AdaBN, 1,000 TRAIN clouds unless noted), '
               'CenterPoint, 34 layers')
    rep.append('M = mean over layers of mean_c |mu_t - mu_s| / sigma_s; V = mean over layers of mean_c |log sigma_t / sigma_s|')
    for key, bad in problems.items():
        rep.append(f'NOT READ {TARGETS[key[0]][0]} {key[1]} s{key[2]}: ' + '; '.join(bad))
    rep.append(f'{"target":12s} {"det":3s} {"seed":>4s} {"job":>6s} {"frames":>11s} {"M":>7s} {"V":>7s} '
               f'{"M_3d":>7s} {"V_3d":>7s} {"M_2d":>7s} {"V_2d":>7s} {"M_head":>7s} {"V_head":>7s} {"M_1st":>7s} {"V_1st":>7s}')
    for (t, det, seed), s in sorted(summ.items(), key=lambda kv: (list(TARGETS).index(kv[0][0]), kv[0][2],
                                                                   ['O', 'P', 'L', 'C1'].index(kv[0][1]))):
        rep.append(f'{TARGETS[t][0]:12s} {det:3s} {seed:4d} {s["job"]:6d} {s["frames"]:5d}/{s["split_frames"]:<5d} '
                   f'{s["M"]:7.3f} {s["V"]:7.3f} {s["M_backbone_3d"]:7.3f} {s["V_backbone_3d"]:7.3f} '
                   f'{s["M_backbone_2d"]:7.3f} {s["V_backbone_2d"]:7.3f} {s["M_dense_head"]:7.3f} {s["V_dense_head"]:7.3f} '
                   f'{s["first_M"]:7.3f} {s["first_V"]:7.3f}')
    o = orders(summ, None if a.rows == 'item119' else sorted({r[0] for r in rows}, key=list(TARGETS).index))
    for t, v in o.items():
        rep.append(f'{TARGETS[t][0]}: P against L on both M and V per seed {v["per_seed"]} -> {v["word"]}')
    text = '\n'.join(rep)
    print(text)
    open(os.path.join(a.out, 'item119_read.txt'), 'w').write(text + '\n')
    json.dump({f'{TARGETS[t][0]}|{d}|{s}': v for (t, d, s), v in summ.items()},
              open(os.path.join(a.out, 'item119_summary.json'), 'w'), indent=1)
    json.dump({f'{TARGETS[t][0]}|{d}|{s}': v for (t, d, s), v in problems.items()},
              open(os.path.join(a.out, 'item119_problems.json'), 'w'), indent=1)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
