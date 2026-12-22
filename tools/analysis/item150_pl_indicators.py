"""Item 150 (experiments_md 20261003_05 §5; design fixed 2026-12-23 00:08 JST before any indicator was computed): do
label-free measurements of the teacher separate the pairs where pseudo-labelling adds from those where it is level, and do
they predict item 149 (teacher 39988) held out? CPU only; target labels enter only through the recorded AP values below.

Per pair, from the teacher's floor passes (score >= 0.0001, after its NMS) that set the student's cuts: the rule A pass on
the target TRAIN split and the rule B pass on the source VAL split. Car = label 1 (column 7), score = column 8.
c(s) = Car boxes per frame with score >= s.
  J1, confidence ratio = [c_tgt(0.5) / c_tgt(0.2)] / [c_src(0.5) / c_src(0.2)]
  J2, yield ratio      = c_tgt(0.5) / c_src(0.5)
Readings: Spearman rho with PL - T over the five pairs and over the four without L->N; "separates" if every present pair
lies strictly on one side of every level pair; for a separating indicator, item 149's prediction from the midpoint between
the nearest present and level values. The direction rule (lattice-thinned teacher -> level) is given beside.

    python analysis/item150_pl_indicators.py --out /home/koyama/data/item150 [--item149 /home/koyama/data/item149/passes]
"""
import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

PL = '/home/koyama/data/pseudo_labels/'
S_LO, S_HI = 0.2, 0.5
# pair: teacher W&B id, T and PL (Car BEV, as trained, recorded), word, recipe note, input step, target passes, source passes
PAIRS = {
    'N->K': dict(wandb='o3l96a3p', T=73.71, PL=76.64, step='accumulation',
                 tgt=['legaldepth27468_kitti_train'],
                 src=['legaldepth27468_nuscenes_val_n008_15sweeps', 'legaldepth27468_nuscenes_val_n015_10sweeps']),
    'N->W': dict(wandb='jguwly5u', T=51.58, PL=55.68, step='accumulation',
                 tgt=['jguwly5u_ep20_waymo_train_int10_thr0.0001'],
                 src=['legaldepth27471gb_nuscenes_val_n008', 'legaldepth27471gb_nuscenes_val_n015']),
    'L->N': dict(wandb='ldb35c2o', T=23.17, PL=34.59, step='none (AdaBN-adapted teacher, DSNorm student)',
                 tgt=['item94_l2n_nuscenes_train_adabn'], src=['item94_l2n_lyft_val_astrained']),
    'W->N': dict(wandb='87h61vfd', T=36.12, PL=36.70, step='lattice thinning',
                 tgt=['87h61vfd_ep7_nuscenes_train_thr0.0001'], src=['87h61vfd_ep7_waymo_val_int5_ringpattern_thr0.0001']),
    'P_s->N': dict(wandb='lf9c36yn', T=33.93, PL=33.93 + 1.45, step='lattice thinning',
                   tgt=['lf9c36yn_ep115_nuscenes_train_thr0.0001'], src=['lf9c36yn_ep115_pandaset_val_ringpattern']),
}
ITEM149 = dict(wandb='itfkc9od', step='lattice thinning', tgt=['rule_a'], src=['rule_b_lyft40', 'rule_b_lyft64'])


def word(d):
    return 'present' if d >= 2.0 else ('level' if d > -2.0 else 'lowers')


def pass_file(d):
    for name in ('ps_label_e0.pkl', 'rule_b_pass.pkl'):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError('no pass file in %s' % d)


def pass_teacher(d):
    """W&B run ids named in the pass's log lines that load a checkpoint."""
    ids = set()
    for name in ('generate.log', 'rule_b.log'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            ids |= set(re.findall(r'run-\d{8}_\d{6}-([a-z0-9]{8})/files/ckpt', open(p).read()))
    return ids


def boxes_of(v):
    """(N, 9) boxes of one frame entry: ps_label_e0.pkl {'gt_boxes'} or rule_b_pass.pkl {'pred'}."""
    b = v['gt_boxes'] if 'gt_boxes' in v else v['pred']
    return np.asarray(b, dtype=np.float64).reshape(-1, 9)


def counts(dirs, levels=(S_LO, S_HI)):
    """Car boxes per frame at each score level over the union of the passes' frames."""
    n_frames, tot = 0, np.zeros(len(levels))
    for d in dirs:
        data = pickle.load(open(pass_file(d), 'rb'))
        for v in data.values():
            b = boxes_of(v)
            car = b[np.abs(b[:, 7]) == 1]
            tot += [(car[:, 8] >= s).sum() for s in levels]
            n_frames += 1
    return {'frames': n_frames, **{'c%.1f' % s: float(t / max(n_frames, 1)) for s, t in zip(levels, tot)}}


def indicators(ct, cs):
    j1 = (ct['c0.5'] / ct['c0.2']) / (cs['c0.5'] / cs['c0.2'])
    j2 = ct['c0.5'] / cs['c0.5']
    return {'J1': float(j1), 'J2': float(j2)}


def ranks(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=np.float64)
    for v in np.unique(x):                        # average ranks of ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else None


def separation(vals, words):
    """(separates, side, threshold): every present value strictly above (side 'high') or below ('low') every level value;
    threshold = midpoint between the nearest present and level values."""
    pres = [v for v, w in zip(vals, words) if w == 'present']
    lev = [v for v, w in zip(vals, words) if w == 'level']
    if not pres or not lev:
        return False, None, None
    if min(pres) > max(lev):
        return True, 'high', (min(pres) + max(lev)) / 2.0
    if max(pres) < min(lev):
        return True, 'low', (max(pres) + min(lev)) / 2.0
    return False, None, None


def predict(value, side, thr):
    return 'present' if (value > thr if side == 'high' else value < thr) else 'level'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--item149', default=None, help="item 149's pass directory (41989): adds 39988's held-out prediction")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, problems = {}, []
    for name, p in PAIRS.items():
        dirs_t, dirs_s = [PL + d for d in p['tgt']], [PL + d for d in p['src']]
        for d in dirs_t + dirs_s:
            if p['wandb'] not in pass_teacher(d):
                problems.append('%s: pass %s does not name teacher %s' % (name, d, p['wandb']))
        ct, cs = counts(dirs_t), counts(dirs_s)
        d = p['PL'] - p['T']
        rows[name] = dict(teacher=p['wandb'], step=p['step'], T=p['T'], PL=p['PL'], d=round(d, 2), word=word(d),
                          tgt=ct, src=cs, **indicators(ct, cs))
        print(name, json.dumps(rows[name]), flush=True)
    res = {'pairs': rows, 'problems': problems, 'levels': [S_LO, S_HI], 'readings': {}}
    names = list(rows)
    for key in ('J1', 'J2'):
        for subset, sel in (('five', names), ('four_without_L->N', [n for n in names if n != 'L->N'])):
            vals = [rows[n][key] for n in sel]
            ws = [rows[n]['word'] for n in sel]
            sep, side, thr = separation(vals, ws)
            res['readings']['%s|%s' % (key, subset)] = dict(
                rho=spearman(vals, [rows[n]['d'] for n in sel]), separates=sep, side=side, threshold=thr,
                word='separates' if sep else 'does not explain')
    if a.item149:
        dirs_t = [os.path.join(a.item149, d) for d in ITEM149['tgt']]
        dirs_s = [os.path.join(a.item149, d) for d in ITEM149['src']]
        for d in dirs_t + dirs_s:
            if ITEM149['wandb'] not in pass_teacher(d):
                problems.append('item 149: pass %s does not name teacher %s' % (d, ITEM149['wandb']))
        ct, cs = counts(dirs_t), counts(dirs_s)
        ind = indicators(ct, cs)
        pred = {'direction_rule': 'level'}
        for k, r in res['readings'].items():
            if r['separates']:
                pred[k] = predict(ind[k.split('|')[0]], r['side'], r['threshold'])
        res['item149'] = dict(teacher=ITEM149['wandb'], tgt=ct, src=cs, **ind, predictions=pred)
    lines = ['item 150: label-free teacher indicators against PL - T (Car BEV, as trained); c(s) = Car boxes / frame >= s']
    for n, r in rows.items():
        lines.append('%-7s %-11s d %+6.2f %-7s  tgt c0.2 %6.2f c0.5 %6.2f | src c0.2 %6.2f c0.5 %6.2f | J1 %.3f  J2 %.3f'
                     % (n, r['teacher'], r['d'], r['word'], r['tgt']['c0.2'], r['tgt']['c0.5'], r['src']['c0.2'],
                        r['src']['c0.5'], r['J1'], r['J2']))
    for k, r in res['readings'].items():
        lines.append('%-24s rho %s  %s%s' % (k, 'n/a' if r['rho'] is None else '%+.2f' % r['rho'], r['word'],
                                              '' if not r['separates'] else ' (present %s, threshold %.3f)'
                                              % ('above' if r['side'] == 'high' else 'below', r['threshold'])))
    if 'item149' in res:
        r = res['item149']
        lines.append('item 149 (39988): tgt c0.2 %.2f c0.5 %.2f | src c0.2 %.2f c0.5 %.2f | J1 %.3f J2 %.3f | predictions %s'
                     % (r['tgt']['c0.2'], r['tgt']['c0.5'], r['src']['c0.2'], r['src']['c0.5'], r['J1'], r['J2'],
                        json.dumps(r['predictions'])))
    lines.append('problems: %s' % (problems or 'none'))
    open(os.path.join(a.out, 'item150.txt'), 'w').write('\n'.join(lines) + '\n')
    json.dump(res, open(os.path.join(a.out, 'item150.json'), 'w'), indent=1)
    print('\n'.join(lines))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
