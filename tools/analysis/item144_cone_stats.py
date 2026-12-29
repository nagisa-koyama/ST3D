"""Item 144 (experiments_md T05 §5 item 144): P_s->P_f with the field of view matched, after item 143. ANALYSIS, no
training; design, checks and readings fixed in T05 before this tool opened any file.

Part 1, statistics. Per detector d (S 26389 / 32124, ACC 41381 / 41382, epoch 115), three re-estimations of every BN
layer on 1,000 strided TRAIN clouds in the eval-mode view (analysis/adabn_eval.py --save_stats, bn_stats.npz):
    srccone  the detector's own SOURCE loader (Pandar64; S one sweep, ACC the rule's two), cropped to PandarGT's cone
             AFTER the accumulation (--stats source --stats_point_crop cone)
    srcfull  the same without the crop (--stats source)
    tgt      plain AdaBN on PandarGT (--stats target), item 143's target statistics again
Distances, item 143's measures with s the reference set: mean_shift = mean_c |mu_t - mu_s| / sigma_s,
log_sd_ratio = mean_c |log(sigma_t / sigma_s)|, sigma = sqrt(var + eps); D_M / D_V are the means over the 34 layers.
    D_cone   srccone -> tgt    (the reading)
    D_full   srcfull -> tgt    (beside: re-estimation without the crop)
    D_stored stored  -> tgt    (item 143's quantity, re-derived: check c1)
    D_reest  stored  -> srcfull (check c4)
Reading (item 143's words): r_k = D_cone(ACC_k) / D_cone(S_k) on D_M and D_V, seed-paired; "closer" if r <= 0.80 on both
measures at both seeds, "not closer" if r >= 0.95 on both at both ("further" added at >= 1.25), else "partly". Blocks
(backbone_3d, backbone_2d, dense_head) and the first layer beside with the same words. Beside, no word: r for D_full and
D_stored, and the oracles' (29328 / 29603) item-143 distance D(O stored -> target) with q = D_cone(ACC_k) / D(O_k).
Checks: c1 each tgt run reproduces item 143's D_M and D_V within 0.002; c2 the npz recomputation equals the run's own
bn_gap.json per layer within 1e-4; c3 each run's log names its checkpoint (epoch 115, the job's run), its statistics
mode, crop and 1,000 frames, the stored statistics are identical in the three runs, 34 layers; c4 (stated, not a gate)
h = D_reest(d) / D_stored(S_k) per measure: above 0.5 the cone reading describes re-estimated statistics and is not linked
to item 143's stored-statistics reading.

Part 2, AdaBN-cone (item 45's --bev_mask cone) on 32124, 41381, 41382; 26389 from item 45 (i45_c26389_*). Car BEV AP_R40
at 0.7, rule A in PandarGT's cone. Check c5: each `none` reproduces its record within 0.05; c6: each mask log shows the
BEV mask and 1,000 target frames. Readings, item 99's rule (as items 107 / 141 on this pair): x = mask - none per
detector; y_k = ACC_none_k - S_mask_k (does accumulation stay above the cone-matched AdaBN); "above" / "raises" if the
two-seed mean is >= +2 and both seeds are positive, "below" / "lowers" if <= -2 and both negative, else "within
resolution". Beside: 3D, ACC_mask - S_mask, Pedestrian, and item 143's words on D(stored -> masked target).

    python analysis/item144_cone_stats.py [--out /home/koyama/data/item144]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import item119_bn_mismatch as B  # noqa: E402

OUT = '/home/koyama/data/item144'
SEEDS = (666, 667)
EPOCH = 115
JOBS = {('S', 666): 26389, ('S', 667): 32124, ('ACC', 666): 41381, ('ACC', 667): 41382}
ITEM143_TAGS = {('S', 666): 'i84_pf_ada_26389', ('S', 667): 'i84_pf_ada_32124',
                ('ACC', 666): 'i141_s2f_plain_41381', ('ACC', 667): 'i141_s2f_plain_41382'}
ORACLE_TAGS = {666: 'i100_G_O_s666_29328', 667: 'i100_G_O_s667_29603'}
ARMS = ('srccone', 'srcfull', 'tgt')
ARM_LOG = {'srccone': ('source', 'cone'), 'srcfull': ('source', 'none'), 'tgt': ('target', 'none')}
CLOSER, NOT_CLOSER, FURTHER = 0.80, 0.95, 1.25
REPRO_TOL, FORMULA_TOL, HALF, EPS, N_LAYERS = 0.002, 1e-4, 0.5, 1e-3, 34
PARTS = ('backbone_3d', 'backbone_2d', 'dense_head', 'first')
# part 2: rule A Car BEV / 3D records (none: items 45 / 84 / 141; S 666 mask: item 45)
NONE_REC = {26389: 71.99, 32124: 69.27, 41381: 80.55, 41382: 81.01}
ITEM45 = {'none': (71.99, 51.90), 'mask': (74.49, 57.62)}
ITEM45_MASK_TAG = 'i45_c26389_mask'
NONE_TOL, BAR = 0.05, 2.0
SPLIT = 4880  # Pandar64 and PandarGT TRAIN frames (the same sequences)


def tag(arm, job):
    return f'i144_{arm}_{job}'


# ---------------------------------------------------------------- distances

def layer_gap(s, t, eps=EPS):
    """item 143's per-layer measures with s = (mu, var) the reference and t = (mu, var) the other set."""
    mu0, var0 = (np.asarray(x, dtype=np.float64) for x in s)
    mu1, var1 = (np.asarray(x, dtype=np.float64) for x in t)
    sd0 = np.sqrt(var0 + eps)
    log_sd = 0.5 * np.log((var1 + eps) / (var0 + eps))
    return dict(mean_shift=float((np.abs(mu1 - mu0) / sd0).mean()), log_sd_ratio=float(np.abs(log_sd).mean()))


def gap_between(a, b, order, eps=EPS):
    """{layer: measures} in the given layer order, a the reference set ({layer: (mu, var)})."""
    return {n: layer_gap(a[n], b[n], eps) for n in order}


def summ(per_layer):
    s = B.summarise(per_layer)
    s['M_first'], s['V_first'] = s['first_M'], s['first_V']
    return s


def load_npz(path):
    """{'saved': {layer: (mu, var)}, 'new': {...}} from adabn_eval's bn_stats.npz."""
    z = np.load(path)
    out = {'saved': {}, 'new': {}}
    for k in z.files:
        n, what = k.split('|')
        which, stat = what.split('_')
        out[which].setdefault(n, [None, None])[0 if stat == 'mean' else 1] = z[k]
    return {w: {n: tuple(v) for n, v in d.items()} for w, d in out.items()}


def ratio(a, b, part=''):
    km, kv = (f'M_{part}', f'V_{part}') if part else ('M', 'V')
    div = lambda x, y: x / y if y else float('nan')  # noqa: E731  (a zero distance gives no ratio, and no word)
    return (div(a[km], b[km]), div(a[kv], b[kv]))


def word143(r):
    """item 143's word from {seed: (r_M, r_V)}; both seeds needed."""
    if set(r) != set(SEEDS):
        return 'not read'
    v = [x for pr in r.values() for x in pr]
    if all(x <= CLOSER for x in v):
        return 'closer'
    if all(x >= NOT_CLOSER for x in v):
        return 'not closer (further)' if all(x >= FURTHER for x in v) else 'not closer'
    return 'partly'


def word99(d, up='above', down='below'):
    """item 99's rule on {seed: difference}: mean >= +2 with both seeds positive, mean <= -2 with both negative."""
    if set(d) != set(SEEDS):
        return 'not read'
    v = [d[s] for s in SEEDS]
    m = sum(v) / len(v)
    if m >= BAR and all(x > 0 for x in v):
        return up
    if m <= -BAR and all(x < 0 for x in v):
        return down
    return 'within resolution'


# ---------------------------------------------------------------- logs and files

def one_dir(t, root):
    hits = B.find_gap(t, root)
    return (os.path.dirname(hits[0]), []) if len(hits) == 1 else (None, [f'{len(hits)} bn_gap.json files for {t}'])


def log_text(d):
    lp = sorted(glob.glob(os.path.join(d, 'log_adabn_*.txt')))
    return open(lp[-1], errors='replace').read() if lp else None


def log_field(text, key):
    m = re.search(r'INFO\]\s+%s\s+(\S+)\s*$' % re.escape(key), text, re.M)
    return m.group(1) if m else None


def check_log(text, job, stats, crop, logs, mask=False):
    """c3 / c6: checkpoint of the job's own run at epoch 115, statistics mode, crop, 1,000 frames."""
    bad = []
    if text is None:
        return ['no log_adabn_*.txt']
    f = B.parse_adabn_log(text)
    ck = f.get('ckpt') or ''
    run = B.run_dir_of_job(job, logs)
    if not ck.endswith(f'checkpoint_epoch_{EPOCH}.pth'):
        bad.append(f'checkpoint {ck} is not epoch {EPOCH}')
    if run is None or run not in ck:
        bad.append(f'checkpoint {ck} is not in job {job}\'s run {run}')
    if log_field(text, 'stats') != stats:
        bad.append(f'stats {log_field(text, "stats")}, expected {stats}')
    if (log_field(text, 'stats_point_crop') or 'none') != crop:
        bad.append(f'stats_point_crop {log_field(text, "stats_point_crop")}, expected {crop}')
    if (log_field(text, 'bev_mask') or 'none') != ('cone' if mask else 'none'):
        bad.append(f'bev_mask {log_field(text, "bev_mask")}')
    crop_line = re.search(r'\[adabn\] point crop: statistics from the (\w+) TRAIN points inside the cone of 60 deg about '
                          r'heading 0 deg', text)
    if (crop == 'cone') != bool(crop_line) or (crop_line and crop_line.group(1) != stats):
        bad.append('the point-crop line does not match the arm')
    if mask and not re.search(r'\[adabn\] BEV mask: cone of 60 deg about heading 0 deg', text):
        bad.append('no BEV-mask line')
    if f.get('frames') != 1000:
        bad.append(f'{f.get("frames")} statistics frames, expected 1000')
    if f.get('split_frames') != SPLIT or f.get('dataset') != 'PandasetDataset':
        bad.append(f'statistics from {f.get("split_frames")} frames of {f.get("dataset")}, expected {SPLIT} of PandasetDataset')
    if f.get('mix') not in ('1.0', '1') or f.get('layers') not in ('None', None):
        bad.append(f'mix {f.get("mix")} / layers {f.get("layers")}, expected 1.0 / None')
    return bad


def part1(root, logs):
    det, problems = {}, {}
    for (kind, seed), job in JOBS.items():
        bad, runs = [], {}
        for arm in ARMS:
            d, b = one_dir(tag(arm, job), root)
            bad += [f'{arm}: {x}' for x in b]
            if d is None:
                continue
            npz = os.path.join(d, 'bn_stats.npz')
            if not os.path.exists(npz):
                bad.append(f'{arm}: no bn_stats.npz')
                continue
            stats, crop = ARM_LOG[arm]
            bad += [f'{arm}: {x}' for x in check_log(log_text(d), job, stats, crop, logs)]
            runs[arm] = dict(npz=load_npz(npz), gap=json.load(open(os.path.join(d, 'bn_gap.json'))))
        if len(runs) == 3:
            order = list(runs['tgt']['gap']['per_layer'])
            if len(order) != N_LAYERS:
                bad.append(f'{len(order)} layers, expected {N_LAYERS}')
            for arm in ARMS:
                if list(runs[arm]['gap']['per_layer']) != order or set(runs[arm]['npz']['new']) != set(order):
                    bad.append(f'{arm}: layer set differs')
            if not bad:
                st = runs['tgt']['npz']['saved']
                for arm in ('srccone', 'srcfull'):
                    o = runs[arm]['npz']['saved']
                    if any(not (np.array_equal(o[n][0], st[n][0]) and np.array_equal(o[n][1], st[n][1])) for n in order):
                        bad.append(f'c3: stored statistics differ between tgt and {arm}')
                tg = runs['tgt']['npz']['new']
                stored = gap_between(st, tg, order)
                for arm in ARMS:  # c2: each run's own bn_gap.json from its npz
                    own = gap_between(runs[arm]['npz']['saved'], runs[arm]['npz']['new'], order)
                    for n in order:
                        g = runs[arm]['gap']['per_layer'][n]
                        if (abs(own[n]['mean_shift'] - g['mean_shift']) > FORMULA_TOL
                                or abs(own[n]['log_sd_ratio'] - g['log_sd_ratio']) > FORMULA_TOL):
                            bad.append(f'c2: {arm} {n} npz recomputation off its bn_gap.json')
                            break
                d143, b143 = one_dir(ITEM143_TAGS[(kind, seed)], root)
                if d143 is None:
                    bad += [f'c1: {x}' for x in b143]
                else:
                    ref = summ(json.load(open(os.path.join(d143, 'bn_gap.json')))['per_layer'])
                    s_st = summ(stored)
                    if abs(s_st['M'] - ref['M']) > REPRO_TOL or abs(s_st['V'] - ref['V']) > REPRO_TOL:
                        bad.append(f'c1: D_stored {s_st["M"]:.4f} / {s_st["V"]:.4f} against item 143 '
                                   f'{ref["M"]:.4f} / {ref["V"]:.4f}')
                if not bad:
                    det[(kind, seed)] = dict(
                        job=job, cone=summ(gap_between(runs['srccone']['npz']['new'], tg, order)),
                        full=summ(gap_between(runs['srcfull']['npz']['new'], tg, order)), stored=summ(stored),
                        reest=summ(gap_between(st, runs['srcfull']['npz']['new'], order)))
        if bad:
            problems[(kind, seed)] = bad
    oracle = {}
    for seed, t in ORACLE_TAGS.items():
        d, b = one_dir(t, root)
        if d is not None:
            oracle[seed] = summ(json.load(open(os.path.join(d, 'bn_gap.json')))['per_layer'])
    return det, oracle, problems


def readings1(det, oracle):
    out = {}
    for which in ('cone', 'full', 'stored'):
        r = {s: ratio(det[('ACC', s)][which], det[('S', s)][which]) for s in SEEDS
             if ('ACC', s) in det and ('S', s) in det}
        out[which] = dict(r=r, word=word143(r))
        out[which]['parts'] = {}
        for p in PARTS:
            rp = {s: ratio(det[('ACC', s)][which], det[('S', s)][which], p) for s in r}
            out[which]['parts'][p] = dict(r=rp, word=word143(rp))
    out['h'] = {f'{k}_{s}': (det[(k, s)]['reest']['M'] / det[('S', s)]['stored']['M'],
                             det[(k, s)]['reest']['V'] / det[('S', s)]['stored']['V'])
                for (k, s) in det if ('S', s) in det}
    out['h_over_half'] = sorted(k for k, v in out['h'].items() if max(v) > HALF)
    out['q_oracle'] = {s: ratio(det[('ACC', s)]['cone'], oracle[s]) for s in SEEDS if ('ACC', s) in det and s in oracle}
    return out


# ---------------------------------------------------------------- part 2

ROW_RE = re.compile(r'^(\S+)\s+([\d.]+) /\s+([\d.]+)\s+([\d.]+) /\s+([\d.]+)\s*$')


def parse_protocols(path):
    """{label: (rule A BEV, rule A 3D)} from pandaset_eval_protocols' table (as_scored then rule_A)."""
    out = {}
    for line in open(path):
        m = ROW_RE.match(line.rstrip())
        if m:
            out[m.group(1)] = (float(m.group(4)), float(m.group(5)))
    return out


def part2(root, logs, car, ped):
    problems, ap = {}, {}
    for job in (32124, 41381, 41382):
        bad = []
        for arm, mask in (('none', False), ('mask', True)):
            lab = f'{arm}_{job}'
            if lab not in car:
                bad.append(f'{lab}: no rule A row')
                continue
            ap[(arm, job)] = dict(car=car[lab], ped=ped.get(lab))
            if mask:
                d, b = one_dir(tag('mask', job), root)
                bad += [f'{lab}: {x}' for x in b]
                if d is not None:
                    bad += [f'{lab}: {x}' for x in check_log(log_text(d), job, 'target', 'none', logs, mask=True)]
        if ('none', job) in ap and abs(ap[('none', job)]['car'][0] - NONE_REC[job]) > NONE_TOL:
            bad.append(f'c5: none {ap[("none", job)]["car"][0]:.2f} against the record {NONE_REC[job]:.2f}')
        if bad:
            problems[job] = bad
    ap[('none', 26389)] = dict(car=ITEM45['none'], ped=None)
    ap[('mask', 26389)] = dict(car=ITEM45['mask'], ped=None)
    return ap, problems


def readings2(ap, root, ok_jobs):
    j = {('S', 666): 26389, ('S', 667): 32124, ('ACC', 666): 41381, ('ACC', 667): 41382}
    have = lambda k, s: j[(k, s)] in ok_jobs  # noqa: E731
    out = {}
    for k, up, down in (('S', 'raises', 'lowers'), ('ACC', 'raises', 'lowers')):
        x = {s: ap[('mask', j[(k, s)])]['car'][0] - ap[('none', j[(k, s)])]['car'][0] for s in SEEDS if have(k, s)}
        x3 = {s: ap[('mask', j[(k, s)])]['car'][1] - ap[('none', j[(k, s)])]['car'][1] for s in SEEDS if have(k, s)}
        out[f'x_{k}'] = dict(bev=x, d3=x3, word=word99(x, up, down))
    y = {s: ap[('none', j[('ACC', s)])]['car'][0] - ap[('mask', j[('S', s)])]['car'][0] for s in SEEDS
         if have('ACC', s) and have('S', s)}
    out['y'] = dict(bev=y, word=word99(y))
    out['acc_mask_minus_s_mask'] = {s: ap[('mask', j[('ACC', s)])]['car'][0] - ap[('mask', j[('S', s)])]['car'][0]
                                    for s in SEEDS if have('ACC', s) and have('S', s)}
    # item 143's distance against the cone-masked target statistics, beside
    dm = {}
    for (k, s), job in j.items():
        d, _ = one_dir(ITEM45_MASK_TAG if job == 26389 else tag('mask', job), root)
        if d is not None and job in ok_jobs:
            dm[(k, s)] = summ(json.load(open(os.path.join(d, 'bn_gap.json')))['per_layer'])
    r = {s: ratio(dm[('ACC', s)], dm[('S', s)]) for s in SEEDS if ('ACC', s) in dm and ('S', s) in dm}
    out['masked_distance'] = dict(r=r, word=word143(r),
                                  D={f'{k}_{s}': (v['M'], v['V']) for (k, s), v in dm.items()})
    return out


# ---------------------------------------------------------------- main

def main(argv=None):
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('--out', default=OUT)
    ap_.add_argument('--root', default=B.OUTPUT_ROOT)
    ap_.add_argument('--logs', default=os.path.join(B.ST3D_TOOLS, 'logs'))
    ap_.add_argument('--car', default=None, help='protocols_Car_<job>.txt of part 2 (default: newest in --out)')
    ap_.add_argument('--ped', default=None)
    a = ap_.parse_args(argv)
    newest = lambda c: (sorted(glob.glob(os.path.join(a.out, f'protocols_{c}_*.txt')), key=os.path.getmtime)  # noqa
                        or [None])[-1]
    car_p, ped_p = a.car or newest('Car'), a.ped or newest('Pedestrian')
    rep, res = [], dict(part1={}, part2={})

    det, oracle, prob1 = part1(a.root, a.logs)
    res['part1']['problems'] = {f'{k}_{s}': v for (k, s), v in prob1.items()}
    rep.append('PART 1 (statistics; P_s->P_f; D_M / D_V over 34 layers)')
    for (k, s), v in sorted(det.items()):
        rep.append(f'  {k:3s} {s} job {v["job"]}: D_cone {v["cone"]["M"]:.4f} / {v["cone"]["V"]:.4f}   D_full '
                   f'{v["full"]["M"]:.4f} / {v["full"]["V"]:.4f}   D_stored {v["stored"]["M"]:.4f} / '
                   f'{v["stored"]["V"]:.4f}   D_reest {v["reest"]["M"]:.4f} / {v["reest"]["V"]:.4f}')
    for s, v in sorted(oracle.items()):
        rep.append(f'  O   {s} (item 143, stored -> target): {v["M"]:.4f} / {v["V"]:.4f}')
    for k, v in sorted(prob1.items()):
        rep.append(f'  NOT READ {k}: ' + '; '.join(v))
    ok1 = not prob1 and len(det) == 4
    if ok1:
        r1 = readings1(det, oracle)
        res['part1']['readings'] = json.loads(json.dumps(r1, default=str))
        fm = lambda r: ', '.join(f's{x}: M {m:.3f} V {v:.3f}' for x, (m, v) in sorted(r.items()))  # noqa: E731
        rep.append(f'  READING r = D_cone(ACC) / D_cone(S) [{fm(r1["cone"]["r"])}] -> {r1["cone"]["word"]}')
        for p, v in r1['cone']['parts'].items():
            rep.append(f'    {p}: [{fm(v["r"])}] -> {v["word"]}')
        rep.append(f'  beside: D_full r [{fm(r1["full"]["r"])}] -> {r1["full"]["word"]}; D_stored r '
                   f'[{fm(r1["stored"]["r"])}] -> {r1["stored"]["word"]}; q = D_cone(ACC) / D(O) [{fm(r1["q_oracle"])}]')
        rep.append(f'  c4 h = D_reest / D_stored(S): ' + ', '.join(f'{k} {m:.2f} / {v:.2f}' for k, (m, v)
                                                                   in sorted(r1['h'].items()))
                   + (f'; ABOVE 0.5 for {r1["h_over_half"]}: the cone reading describes re-estimated statistics and is '
                      f'not linked to item 143\'s stored-statistics reading' if r1['h_over_half'] else '; all <= 0.5'))

    rep.append('PART 2 (AdaBN-cone; Car BEV AP_R40 0.7, rule A in the cone)')
    if car_p is None:
        ok2 = False
        rep.append('  NOT READ: no protocols_Car_*.txt')
    else:
        car = parse_protocols(car_p)
        ped = parse_protocols(ped_p) if ped_p else {}
        ap, prob2 = part2(a.root, a.logs, car, ped)
        res['part2']['problems'] = {str(k): v for k, v in prob2.items()}
        for (arm, job), v in sorted(ap.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            rep.append(f'  {arm:4s} {job}: Car {v["car"][0]:.2f} / {v["car"][1]:.2f}'
                       + (f'   Ped {v["ped"][0]:.2f} / {v["ped"][1]:.2f}' if v['ped'] else ''))
        for k, v in sorted(prob2.items()):
            rep.append(f'  NOT READ {k}: ' + '; '.join(v))
        ok_jobs = {26389} | {j for j in (32124, 41381, 41382) if j not in prob2}
        r2 = readings2(ap, a.root, ok_jobs)
        res['part2']['readings'] = json.loads(json.dumps(r2, default=str))
        res['part2']['ap'] = {f'{arm}_{job}': v for (arm, job), v in ap.items()}
        ok2 = not prob2
        f1 = lambda d: ', '.join(f's{s} {x:+.2f}' for s, x in sorted(d.items()))  # noqa: E731
        rep.append(f'  READING x_S = mask - none [{f1(r2["x_S"]["bev"])}] -> {r2["x_S"]["word"]}   (3D '
                   f'{f1(r2["x_S"]["d3"])})')
        rep.append(f'  READING x_ACC = mask - none [{f1(r2["x_ACC"]["bev"])}] -> {r2["x_ACC"]["word"]}   (3D '
                   f'{f1(r2["x_ACC"]["d3"])})')
        rep.append(f'  READING y = ACC_none - S_mask [{f1(r2["y"]["bev"])}] -> {r2["y"]["word"]}')
        rep.append(f'  beside: ACC_mask - S_mask [{f1(r2["acc_mask_minus_s_mask"])}]; D(stored -> masked target) r '
                   f'[{", ".join(f"s{s}: M {m:.3f} V {v:.3f}" for s, (m, v) in sorted(r2["masked_distance"]["r"].items()))}]'
                   f' -> {r2["masked_distance"]["word"]}')
    text = '\n'.join(rep)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'item144_read.txt'), 'w').write(text + '\n')
    json.dump(res, open(os.path.join(a.out, 'item144_read.json'), 'w'), indent=1, default=str)
    return 0 if ok1 and ok2 else 1


if __name__ == '__main__':
    sys.exit(main())
