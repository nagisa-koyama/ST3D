"""Item 78 (experiments_md 20261003_05 §5 item 78): is item 72's KITTI intensity swap harsher on Pedestrian because its
per-ring map pools every point, with no class split? CPU, labelled ANALYSIS: KITTI and nuScenes TRAIN GT boxes give the
classes, and nothing feeds a method.

Points: the readers of analysis/gates/intensity_gate_classes.py (20261002_02 §4), 1,000 strided TRAIN frames each.
KITTI is read in its +-40 deg camera cone, nuScenes keyframes (MAX_SWEEPS 1, as the table's nuScenes side) in nuScenes
units (raw / 255). Labels Car, Pedestrian, Cyclist, background (15 % of background points kept); halves A / B = even /
odd frame. Rings: the table's, 0/10/20/30/40/50/75 m horizontal range.

G = the swap's own map: pcdet/datasets/intensity_swap.map_values on nuscenes2kitti_rings.npz, the function the swap row
runs. M_c = a class-aware map: per ring, KITTI class c onto nuScenes class c, fitted on half A, applied to half B.
Per label and ring, on KITTI half B (K) against nuScenes half B (N):
  (a) shift_G = W1(K, G(K))      the train / test shift the swap row trains under (it is tested on native KITTI)
  (b) shift_M = W1(K, M_c(K))    the same shift under a class-aware swap
  (c) err_G = W1(G(K), N), err_M = W1(M_c(K), N), floor = W1(N_A, N)
  (d) AUC of the class against background in the ring: KITTI native, G-mapped (equal by monotonicity: a check),
      class-aware (class by M_c, background by M_background), nuScenes
  medians of K, G(K), M_c(K) and N.
rho_c = sum_r n_r shift_M / sum_r n_r shift_G over the rings read (>= 200 points of the label in every half on both
sides), n_r = the label's KITTI half-B points. Words (T05 item 78): rho >= 0.67 "pooling is not the main cause";
rho <= 0.33 "pooling makes most of the shift"; otherwise "partly".

    GATE_CACHE=/home/koyama/data/item78/cache python analysis/item78_intensity_fgbg.py --out /home/koyama/data/item78
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis' / 'gates'))
import _init_path  # noqa: E402,F401

TABLE = '/home/koyama/data/intensity_tables/nuscenes2kitti_rings.npz'
LABELS = ['Car', 'Pedestrian', 'Cyclist', 'background']
BG = 3
MIN_PTS = 200
KITTI_STEP = 0.01      # KITTI intensities are stored at 0.01 (the table's from_step)
BG_KEEP = 0.15         # intensity_gate_classes keeps this share of background points
NUS_MEDIAN_TOL = 0.02  # the reader's nuScenes pooled median against the table's to_q median, per ring
AUC_TOL = 0.02         # G is monotone per ring: AUC after G equals native AUC up to the dequantization draw


def w1(a, b):
    q = np.linspace(0, 1, 201)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def dequantize(x, step, rng):
    return x + rng.uniform(-step / 2, step / 2, len(x)) if step else x


def class_map(fs, ft, step, rng):
    """Quantile map from the values `fs` (dequantised over `step`) onto the distribution of `ft`."""
    s = np.sort(dequantize(np.asarray(fs, dtype=np.float64), step, rng))
    q = np.linspace(0, 1, 201)
    tq = np.quantile(ft, q)
    return lambda x: np.interp(np.searchsorted(s, dequantize(np.asarray(x, dtype=np.float64), step, rng)) / len(s), q, tq)


def auc(pos, neg):
    """P(pos > neg) + P(tie) / 2, exact on the sorted negatives; nan below 50 points on either side."""
    if len(pos) < 50 or len(neg) < 50:
        return float('nan')
    neg = np.sort(neg)
    return float(np.mean((np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')) / 2.0) / len(neg))


def word(rho):
    if rho is None or not np.isfinite(rho):
        return 'not read'
    if rho >= 0.67:
        return 'pooling is not the main cause'
    if rho <= 0.33:
        return 'pooling makes most of the shift'
    return 'partly'


def pooled_median(X, lo, hi, half=None):
    """Median of every point in the ring with background re-weighted to the cloud's share (1 / BG_KEEP copies)."""
    m = (X[:, 0] >= lo) & (X[:, 0] < hi)
    if half is not None:
        m &= X[:, 3] == half
    fg, bg = X[m & (X[:, 2] < BG), 1], X[m & (X[:, 2] == BG), 1]
    return float(np.median(np.concatenate([fg] + [bg] * int(round(1 / BG_KEEP))))) if len(fg) + len(bg) else float('nan')


def measure(K, N, G, edges, rng, min_pts=MIN_PTS, step=KITTI_STEP):
    """K, N: rows (range, intensity, label 0..3, half) of KITTI and nuScenes (nuScenes in its pipeline units).
    G(values, ranges) -> mapped values (the swap's map). One dict per (label, ring)."""
    Kg = G(K[:, 1], K[:, 0])
    out = []
    for c, name in enumerate(LABELS):
        for lo, hi in zip(edges[:-1], edges[1:]):
            kr = (K[:, 0] >= lo) & (K[:, 0] < hi)
            nr = (N[:, 0] >= lo) & (N[:, 0] < hi)
            kA, kB = kr & (K[:, 2] == c) & (K[:, 3] == 0), kr & (K[:, 2] == c) & (K[:, 3] == 1)
            nA, nB = nr & (N[:, 2] == c) & (N[:, 3] == 0), nr & (N[:, 2] == c) & (N[:, 3] == 1)
            d = dict(label=name, ring='%g-%g' % (lo, hi), n_kitti=int(kB.sum()), n_nus=int(nB.sum()),
                     read=bool(min(kA.sum(), kB.sum(), nA.sum(), nB.sum()) >= min_pts))
            if not d['read']:
                out.append(d)
                continue
            M = class_map(K[kA, 1], N[nA, 1], step, rng)
            k, g, m, n = K[kB, 1], Kg[kB], M(K[kB, 1]), N[nB, 1]
            d.update(shift_G=w1(k, g), shift_M=w1(k, m), err_G=w1(g, n), err_M=w1(m, n), floor=w1(N[nA, 1], n),
                     med_K=float(np.median(k)), med_G=float(np.median(g)), med_M=float(np.median(m)),
                     med_N=float(np.median(n)))
            if c != BG:
                bK = kr & (K[:, 2] == BG) & (K[:, 3] == 1)
                bN = nr & (N[:, 2] == BG) & (N[:, 3] == 1)
                Mb = class_map(K[kr & (K[:, 2] == BG) & (K[:, 3] == 0), 1], N[nr & (N[:, 2] == BG) & (N[:, 3] == 0), 1],
                               step, rng)
                d.update(auc_K=auc(k, K[bK, 1]), auc_G=auc(g, Kg[bK]), auc_M=auc(m, Mb(K[bK, 1])), auc_N=auc(n, N[bN, 1]))
            out.append(d)
    return out


def pooled(rows, label):
    """rho and the n-weighted (a), (b), (c) over the label's rings read."""
    rs = [r for r in rows if r['label'] == label and r['read']]
    n = sum(r['n_kitti'] for r in rs)
    if not rs or n == 0:
        return dict(label=label, rings=0, rho=None, word='not read')
    wsum = lambda k: sum(r['n_kitti'] * r[k] for r in rs) / n
    a, b = wsum('shift_G'), wsum('shift_M')
    rho = b / a if a > 0 else None
    return dict(label=label, rings=len(rs), n_kitti=n, shift_G=a, shift_M=b, err_G=wsum('err_G'), err_M=wsum('err_M'),
                floor=wsum('floor'), rho=rho, word=word(rho))


def checks(rows, K, N, tables):
    """Failures as strings (empty = pass)."""
    fails = []
    edges = tables['edges']
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        med = pooled_median(N, lo, hi)
        if np.isfinite(med) and abs(med - tables['to_q'][i, 100]) > NUS_MEDIAN_TOL:
            fails.append('ring %g-%g: nuScenes pooled median %.3f vs the table to_q %.3f' % (lo, hi, med, tables['to_q'][i, 100]))
    for r in rows:
        if r['read'] and r['label'] != 'background' and np.isfinite(r['auc_K']) and abs(r['auc_G'] - r['auc_K']) > AUC_TOL:
            fails.append('%s %s: AUC after G %.3f vs native %.3f (G is not monotone?)' % (r['label'], r['ring'], r['auc_G'], r['auc_K']))
    return fails


def report(rows, pools, K, N, tables, fails):
    L = ['item 78: KITTI -> nuScenes intensity swap (nuscenes2kitti_rings.npz), per class and ring; KITTI half B',
         'W1 and medians in pipeline units (KITTI as stored, nuScenes raw / 255); "-" = fewer than %d points in a half' % MIN_PTS,
         '', 'label       ring   | n K/N         | (a) shG  (b) shM | (c) errG errM floor | med K    G      M      N     '
         '| AUC K   G     M     N']
    for r in rows:
        h = '%-10s %6s | %6d/%7d' % (r['label'], r['ring'], r['n_kitti'], r['n_nus'])
        if not r['read']:
            L.append(h + ' |  -')
            continue
        s = h + ' |  %.3f   %.3f   |  %.3f %.3f %.3f   | %.3f  %.3f  %.3f  %.3f' % (
            r['shift_G'], r['shift_M'], r['err_G'], r['err_M'], r['floor'], r['med_K'], r['med_G'], r['med_M'], r['med_N'])
        if 'auc_K' in r:
            s += ' | %.3f %.3f %.3f %.3f' % (r['auc_K'], r['auc_G'], r['auc_M'], r['auc_N'])
        L.append(s)
    L += ['', 'pooled over the rings read, weighted by KITTI half-B points:']
    for p in pools:
        if p['rho'] is None:
            L.append('  %-10s not read' % p['label'])
            continue
        L.append('  %-10s rings %d  (a) %.3f  (b) %.3f  rho %.2f  -> %s;  (c) errG %.3f errM %.3f floor %.3f' % (
            p['label'], p['rings'], p['shift_G'], p['shift_M'], p['rho'], p['word'], p['err_G'], p['err_M'], p['floor']))
    e = tables['edges']
    L += ['', 'pooled medians per ring (background re-weighted): reader vs table',
          '  ring    KITTI cone  table from_q (360 deg) | nuScenes  table to_q']
    for i, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        L.append('  %g-%g  %.3f       %.3f                  | %.3f     %.3f' % (
            lo, hi, pooled_median(K, lo, hi), tables['from_q'][i, 100], pooled_median(N, lo, hi), tables['to_q'][i, 100]))
    L += ['', 'checks: ' + ('pass' if not fails else 'FAIL')] + ['  ' + f for f in fails]
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=1000)
    a = ap.parse_args()
    import intensity_gate_classes as gate  # the readers of 20261002_02 §4 (GATE_CACHE keeps their point tables)
    from pcdet.datasets import intensity_swap
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    K = gate.cached('kitti', lambda: gate.kitti(a.frames))
    N = gate.cached('nuscenes', lambda: gate.nuscenes(a.frames)).copy()
    N[:, 1] = N[:, 1] / 255.0
    tables = intensity_swap.load_tables(TABLE)
    rng = np.random.RandomState(78)
    G = lambda v, r: intensity_swap.map_values(v, r, tables, rng)
    rows = measure(K, N, G, list(tables['edges']), rng)
    pools = [pooled(rows, lab) for lab in LABELS]
    fails = checks(rows, K, N, tables)
    text = report(rows, pools, K, N, tables, fails)
    print(text)
    (out / 'item78_read.txt').write_text(text + '\n')
    (out / 'item78_rows.json').write_text(json.dumps(dict(rows=rows, pooled=pools, fails=fails), indent=1))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
