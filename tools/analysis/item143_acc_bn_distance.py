"""Item 143: are the accumulation detector's stored BN statistics closer to the target's than the single-sweep
detector's? (experiments_md T05 §5 item 143; design and readings fixed there before this tool opened any file.)

No GPU and no label. Every row is a `bn_gap.json` that analysis/adabn_eval.py wrote beside a full-AdaBN scoring
(pcdet/utils/adabn_utils.py `bn_gap`, unchanged since cb91049): per BN layer, the stored running statistics against those
re-estimated on 1,000 strided unlabelled target TRAIN clouds in the eval-mode view,

    mean_shift   = mean_c |mu_t - mu_s| / sigma_s
    log_sd_ratio = mean_c |log(sigma_t / sigma_s)|

D_M and D_V are the means over the 34 layers. Per pair and seed k in {666, 667}: r = D(ACC_k) / D(S_k) on each measure;
"closer" if r <= 0.80 on both measures at both seeds, "not closer" if r >= 0.95 on both at both ("further" added when
r >= 1.25 on both at both), else "partly". Against the oracle, q = D(ACC_k) / D(O_k): "further than the oracle" if
q >= 2 on both at both, "at the oracle" if q <= 1.25 on both at both, else "between". The same words by block (3D
backbone, 2D backbone, head) and for the first layer are secondary. STACK and the pseudo-labelled students (PL) are
printed beside, with no word. The AP under AdaBN (Car BEV R40 at 0.7, the middle column) is read from each log, beside.
Analysis 2 (R5, added at 15:37 JST 2026-12-21, before any EQ row trained): the equal-count control EQ (41648 / 41649) on N->K
and N->W, r = D(EQ_k) / D(S_k) with the same words; D(EQ) / D(ACC) and D(EQ) / D(STACK) beside, no word
(item143_eq_readings.json).

    python analysis/item143_acc_bn_distance.py [--out /home/koyama/data/item143]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import item119_bn_mismatch as B  # noqa: E402

OUT = '/home/koyama/data/item143'
PAIRS = {'NK': dict(name='N->K', dataset='KittiDataset', split=3712),
         'NW': dict(name='N->W', dataset='WaymoDataset', split=31617),
         'PF': dict(name='P_s->P_f', dataset='PandasetDataset', split=4880, LIDAR_DEVICE='1')}
RANGE = '[-75.2, -75.2, -2, 75.2, 75.2, 4]'
DETS = ('S', 'ACC', 'O', 'STACK', 'PL', 'EQ')
WORDED = ('S', 'ACC', 'O', 'EQ')
EQ_PAIRS = ('NK', 'NW')
SEEDS = (666, 667)
CLOSER, NOT_CLOSER, FURTHER = 0.80, 0.95, 1.25
ORACLE_FAR, ORACLE_AT = 2.0, 1.25
BLOCKS = ('backbone_3d', 'backbone_2d', 'dense_head', 'first')

# (pair, detector, seed, training job, scoring tag, epoch)
ROWS = [
    ('NK', 'S', 666, 25743, 'i39_adabn_s666', 20), ('NK', 'S', 667, 31818, 'i39_adabn_s667', 20),
    ('NK', 'S', 668, 32207, 'i39_adabn_s668', 20),
    ('NK', 'ACC', 666, 29354, 'i105a_T29354_target', 20), ('NK', 'ACC', 667, 38469, 'i105a_T38469_target', 20),
    ('NK', 'O', 666, 26843, 'i42a_K_O_s666_26843', 152), ('NK', 'O', 667, 31817, 'i42a_K_O_s667_31817', 152),
    ('NK', 'O', 668, 38091, 'i96_K_O_s668_38091', 152),
    ('NK', 'STACK', 666, 26966, 'i143_k_stack_target_s666_26966', 20),
    ('NK', 'STACK', 667, 38103, 'i143_k_stack_target_s667_38103', 20),
    ('NK', 'PL', 666, 38624, 'i105a_S38624_target', 20), ('NK', 'PL', 667, 38627, 'i105a_S38627_target', 20),
    ('NK', 'EQ', 666, 41648, 'i143_k_eq_target_s666_41648', 20), ('NK', 'EQ', 667, 41649, 'i143_k_eq_target_s667_41649', 20),
    ('NW', 'S', 666, 25743, 'i84_n2w_ada_25743', 20), ('NW', 'S', 667, 31818, 'i84_n2w_ada_31818', 20),
    ('NW', 'S', 668, 32207, 'i84_n2w_ada_32207', 20),
    ('NW', 'ACC', 666, 29354, 'i101_T_s666_29354_target', 20), ('NW', 'ACC', 667, 38469, 'i101_T_s667_38469_target', 20),
    ('NW', 'O', 666, 31624, 'i42a_W_O_s666_31624', 7), ('NW', 'O', 667, 31811, 'i42a_W_O_s667_31811', 7),
    ('NW', 'STACK', 666, 26966, 'i143_w_stack_target_s666_26966', 20),
    ('NW', 'STACK', 667, 38103, 'i143_w_stack_target_s667_38103', 20),
    ('NW', 'PL', 666, 29511, 'i107_n2w_plain_29511', 20), ('NW', 'PL', 667, 40089, 'i107_n2w_plain_40089', 20),
    ('NW', 'EQ', 666, 41648, 'i143_w_eq_target_s666_41648', 20), ('NW', 'EQ', 667, 41649, 'i143_w_eq_target_s667_41649', 20),
    ('PF', 'S', 666, 26389, 'i84_pf_ada_26389', 115), ('PF', 'S', 667, 32124, 'i84_pf_ada_32124', 115),
    ('PF', 'ACC', 666, 41381, 'i141_s2f_plain_41381', 115), ('PF', 'ACC', 667, 41382, 'i141_s2f_plain_41382', 115),
    ('PF', 'O', 666, 29328, 'i100_G_O_s666_29328', 115), ('PF', 'O', 667, 29603, 'i100_G_O_s667_29603', 115),
]


def view_fields(text):
    """The target view the statistics were taken in: DATA_CONFIG_TAR's key if the log prints it, else DATA_CONFIG's."""
    out = {}
    for key in ('FOV_POINTS_ONLY', 'POINT_CLOUD_RANGE', 'SHIFT_COOR', 'LIDAR_DEVICE'):
        m = (re.search(r'cfg\.DATA_CONFIG_TAR\.' + key + r': (.+)', text)
             or re.search(r'cfg\.DATA_CONFIG\.' + key + r': (.+)', text))
        out[key] = m.group(1).strip() if m else None
    return out


def car_bev_ap(text):
    """Car BEV AP_R40 at 0.7, the middle column (KITTI moderate; elsewhere the three columns are equal), or None."""
    m = re.search(r'Car AP_R40@0\.70, 0\.70, 0\.70:\n(?:.*\n)?bev\s+AP:([\d.]+), ([\d.]+), ([\d.]+)', text)
    return float(m.group(2)) if m else None


def check_view(view, pair):
    bad = []
    if view.get('FOV_POINTS_ONLY') != 'False':
        bad.append(f'FOV_POINTS_ONLY {view.get("FOV_POINTS_ONLY")}, expected False')
    if view.get('POINT_CLOUD_RANGE') != RANGE:
        bad.append(f'POINT_CLOUD_RANGE {view.get("POINT_CLOUD_RANGE")}, expected {RANGE}')
    if 'LIDAR_DEVICE' in PAIRS[pair] and view.get('LIDAR_DEVICE') != PAIRS[pair]['LIDAR_DEVICE']:
        bad.append(f'LIDAR_DEVICE {view.get("LIDAR_DEVICE")}, expected {PAIRS[pair]["LIDAR_DEVICE"]}')
    return bad


def read_row(pair, det, seed, job, tag, epoch, root, logs):
    """(summary dict, per_layer, problems) of one row."""
    hits = B.find_gap(tag, root)
    if len(hits) != 1:
        return None, None, [f'{len(hits)} bn_gap.json files for {tag}']
    gap = json.load(open(hits[0]))
    lp = sorted(glob.glob(os.path.join(os.path.dirname(hits[0]), 'log_adabn_*.txt')))
    if not lp:
        return None, None, ['no log_adabn_*.txt beside bn_gap.json']
    text = open(lp[-1], errors='replace').read()
    fields = B.parse_adabn_log(text)
    bad = B.check_row(gap, fields, B.run_dir_of_job(job, logs), PAIRS[pair]['dataset'])
    if not (fields.get('ckpt') or '').endswith(f'checkpoint_epoch_{epoch}.pth'):
        bad.append(f'checkpoint {fields.get("ckpt")} is not epoch {epoch}')
    if fields.get('split_frames') != PAIRS[pair]['split']:
        bad.append(f'statistics split of {fields.get("split_frames")} frames, expected {PAIRS[pair]["split"]}')
    if fields.get('frames') != 1000:
        bad.append(f'{fields.get("frames")} statistics frames, expected 1000')
    view = view_fields(text)
    bad += check_view(view, pair)
    if bad:
        return None, None, bad
    s = dict(B.summarise(gap['per_layer']), job=job, tag=tag, file=hits[0], frames=fields['frames'],
             split_frames=fields['split_frames'], shift_coor=view['SHIFT_COOR'], ap_adabn=car_bev_ap(text))
    s['M_first'], s['V_first'] = s['first_M'], s['first_V']
    return s, gap['per_layer'], []


def ratios(summ, pair, num, den, part=''):
    """{seed: (r_M, r_V)} for the seeds both rows have, part '' (all layers) or a block / 'first'."""
    km, kv = (f'M_{part}', f'V_{part}') if part else ('M', 'V')
    out = {}
    for seed in SEEDS:
        a, b = summ.get((pair, num, seed)), summ.get((pair, den, seed))
        if a and b:
            out[seed] = (a[km] / b[km], a[kv] / b[kv])
    return out


def word_s(r):
    """The pair's word from {seed: (r_M, r_V)}; both seeds needed."""
    if set(r) != set(SEEDS):
        return 'not read'
    v = [x for pr in r.values() for x in pr]
    if all(x <= CLOSER for x in v):
        return 'closer'
    if all(x >= NOT_CLOSER for x in v):
        return 'not closer (further)' if all(x >= FURTHER for x in v) else 'not closer'
    return 'partly'


def word_o(q):
    if set(q) != set(SEEDS):
        return 'not read'
    v = [x for pr in q.values() for x in pr]
    if all(x >= ORACLE_FAR for x in v):
        return 'further than the oracle'
    if all(x <= ORACLE_AT for x in v):
        return 'at the oracle'
    return 'between'


def readings(summ):
    out = {}
    for pair in PAIRS:
        rec = {}
        for part in ('',) + BLOCKS:
            r = ratios(summ, pair, 'ACC', 'S', part)
            q = ratios(summ, pair, 'ACC', 'O', part)
            rec[part or 'all'] = dict(r=r, q=q, word=word_s(r), oracle_word=word_o(q))
        out[pair] = rec
    return out


def eq_readings(summ):
    """Analysis 2 (R5): EQ against S with the pair's words; against ACC and STACK beside (ratios only)."""
    out = {}
    for pair in EQ_PAIRS:
        r = ratios(summ, pair, 'EQ', 'S')
        out[pair] = dict(r=r, word=word_s(r), acc=ratios(summ, pair, 'EQ', 'ACC'), stack=ratios(summ, pair, 'EQ', 'STACK'))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--root', default=B.OUTPUT_ROOT)
    ap.add_argument('--logs', default=os.path.join(B.ST3D_TOOLS, 'logs'))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    summ, layers, problems = {}, {}, {}
    for pair, det, seed, job, tag, epoch in ROWS:
        s, pl, bad = read_row(pair, det, seed, job, tag, epoch, a.root, a.logs)
        if bad:
            problems[(pair, det, seed)] = bad
        else:
            summ[(pair, det, seed)], layers[(pair, det, seed)] = s, pl
    rd = readings(summ)
    eq = eq_readings(summ)

    with open(os.path.join(a.out, 'item143_per_layer.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pair', 'detector', 'seed', 'job', 'layer_index', 'layer', 'channels', 'mean_shift', 'log_sd_ratio',
                    'max_abs_log_sd_ratio', 'frac_sd_collapse'])
        for (pair, det, seed), pl in layers.items():
            for i, (n, g) in enumerate(pl.items()):
                w.writerow([PAIRS[pair]['name'], det, seed, summ[(pair, det, seed)]['job'], i + 1, n, g['channels'],
                            f'{g["mean_shift"]:.6f}', f'{g["log_sd_ratio"]:.6f}', f'{g["max_abs_log_sd_ratio"]:.6f}',
                            f'{g["frac_sd_collapse"]:.6f}'])
    with open(os.path.join(a.out, 'item143_bn_gap_paths.txt'), 'w') as f:
        for (pair, det, seed), s in summ.items():
            f.write(f'{PAIRS[pair]["name"]}\t{det}\t{seed}\t{s["job"]}\t{s["file"]}\n')

    rep = ['item 143: stored BN statistics against target re-estimates (full AdaBN, 1,000 TRAIN clouds), CenterPoint, 34 '
           'layers; D_M = mean over layers of mean_c |mu_t - mu_s| / sigma_s, D_V = mean over layers of mean_c |log '
           'sigma_t / sigma_s|; AP = Car BEV R40 0.7 under AdaBN (beside)']
    for key, bad in problems.items():
        rep.append(f'NOT READ {PAIRS[key[0]]["name"]} {key[1]} s{key[2]}: ' + '; '.join(bad))
    rep.append(f'{"pair":9s} {"det":5s} {"seed":>4s} {"job":>6s} {"D_M":>6s} {"D_V":>6s} {"M_3d":>6s} {"V_3d":>6s} '
               f'{"M_2d":>6s} {"V_2d":>6s} {"M_hd":>6s} {"V_hd":>6s} {"M_1st":>6s} {"V_1st":>6s} {"AP_ada":>7s} shift')
    order = {d: i for i, d in enumerate(DETS)}
    for (pair, det, seed), s in sorted(summ.items(), key=lambda kv: (list(PAIRS).index(kv[0][0]), order[kv[0][1]],
                                                                       kv[0][2])):
        ap_s = f'{s["ap_adabn"]:7.2f}' if s['ap_adabn'] is not None else f'{"-":>7s}'
        rep.append(f'{PAIRS[pair]["name"]:9s} {det:5s} {seed:4d} {s["job"]:6d} {s["M"]:6.3f} {s["V"]:6.3f} '
                   f'{s["M_backbone_3d"]:6.3f} {s["V_backbone_3d"]:6.3f} {s["M_backbone_2d"]:6.3f} '
                   f'{s["V_backbone_2d"]:6.3f} {s["M_dense_head"]:6.3f} {s["V_dense_head"]:6.3f} '
                   f'{s["M_first"]:6.3f} {s["V_first"]:6.3f} {ap_s} {s["shift_coor"]}')
    for pair, rec in rd.items():
        for part, v in rec.items():
            rs = ', '.join(f's{k}: r_M {m:.3f} r_V {x:.3f}' for k, (m, x) in sorted(v['r'].items()))
            qs = ', '.join(f's{k}: q_M {m:.2f} q_V {x:.2f}' for k, (m, x) in sorted(v['q'].items()))
            lead = 'PAIR WORD' if part == 'all' else f'secondary ({part})'
            rep.append(f'{PAIRS[pair]["name"]} {lead}: ACC / S [{rs}] -> {v["word"]}; ACC / O [{qs}] -> '
                       f'{v["oracle_word"]}')
    for pair, v in eq.items():
        fmt = lambda r: ', '.join(f's{k}: M {m:.3f} V {x:.3f}' for k, (m, x) in sorted(r.items()))  # noqa: E731
        rep.append(f'{PAIRS[pair]["name"]} EQ WORD (R5): EQ / S [{fmt(v["r"])}] -> {v["word"]}; beside EQ / ACC '
                   f'[{fmt(v["acc"])}], EQ / STACK [{fmt(v["stack"])}]')
    text = '\n'.join(rep)
    print(text)
    open(os.path.join(a.out, 'item143_read.txt'), 'w').write(text + '\n')
    json.dump({f'{PAIRS[p]["name"]}|{d}|{s}': v for (p, d, s), v in summ.items()},
              open(os.path.join(a.out, 'item143_summary.json'), 'w'), indent=1)
    json.dump({PAIRS[p]['name']: {part: dict(r={str(k): v for k, v in x['r'].items()},
                                              q={str(k): v for k, v in x['q'].items()},
                                              word=x['word'], oracle_word=x['oracle_word'])
                                  for part, x in rec.items()} for p, rec in rd.items()},
              open(os.path.join(a.out, 'item143_readings.json'), 'w'), indent=1)
    json.dump({PAIRS[p]['name']: {k: ({str(s): x for s, x in v[k].items()} if isinstance(v[k], dict) else v[k])
                                   for k in v} for p, v in eq.items()},
              open(os.path.join(a.out, 'item143_eq_readings.json'), 'w'), indent=1)
    json.dump({f'{PAIRS[p]["name"]}|{d}|{s}': v for (p, d, s), v in problems.items()},
              open(os.path.join(a.out, 'item143_problems.json'), 'w'), indent=1)
    worded_missing = [k for k in problems if k[1] in WORDED and k[2] in SEEDS]
    return 0 if not worded_missing else 1


if __name__ == '__main__':
    sys.exit(main())
