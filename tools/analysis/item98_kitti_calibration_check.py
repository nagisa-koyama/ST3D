"""Item 98's x4 KITTI rows P / L / C1: the thinning each row trains with, against the CenterPoint cell it twins, and what the
IA-SSD view (KITTI cropped to the camera FOV) receives (experiments_md 20261003_05 §5 item 98; ANALYSIS; CPU, minutes).
From ST3D/tools inside the container:

    python analysis/item98_kitti_calibration_check.py [--parts pattern density crop identity] [--frames 1000]
        [--crop_frames 1000] [--identity_frames 60] [--workers 8] [--out JSON]
        [--override ROW=PATH ...] [--identity_rate 1.0]       # wrong-input runs only: every check must then fail

The CenterPoint KITTI cells (P 32283, L 32289, C1 = R3 31414) thin with FIXED values (TRAIN_FACTOR_SWAP), so their logs hold
no calibration line; the values were derived by two CPU tools whose outputs are on disk. Each part reproduces one of them
with the IA-SSD configs, or measures the IA-SSD view:

- pattern: kitti_pattern_count_rates.py's count (360 deg, inside the voxel grid, raw scans through
  kitti_factor_swap.apply_points, frames linspace(0, n - 1, 1000)) with the x4 P config's swap reproduces
  /home/koyama/data/factorswap_s2/kitti_pattern_rates.json: full and lattice points per frame per bin within 0.005 (the
  file rounds to 2 decimals), kept share within 1e-6, and the rate it derives equals the x4 L config's RATE in every bin.
  In the same view the x4 L config's thinning gives P's count: total within 1 %, every bin holding >= 1 % of P's points
  within 5 %.
- density: compute_range_histogram's count (360 deg, range-masked loader output, 1,000 strided frames, 50 bins to 75 m)
  with the x4 O block (FOV crop and budget off, augmentation off) reproduces stats.json's KITTI histogram (per bin within
  0.01 points per frame; 119,608 per frame); the x4 C1 block in the same view keeps kitti x RATE per bin (total within 1 %,
  bins holding >= 1 % within 3 %) and lands within 1 % of nuScenes' 24,719 points per frame (31406, the R3 target).
- crop: the IA-SSD view as trained (FOV crop on, augmentation off, budget removed), 1.5-m bins over the strided TRAIN
  frames, for O, P, L and C1. Pre-declared bands (those of the CenterPoint grid's count check): L / P points per frame within 0.9-1.1 and
  every bin holding >= 1 % of P's points within 0.8-1.25; C1 / O within 5 % of RATE in every bin holding >= 1 % of O's
  points. Reported beside, never tuned: the rates stay CenterPoint's. With each row's configured budget B, SA layers 1 and 2
  per frame (`sa_layers`): a layer whose input holds <= npoint rows takes every row as a centre (pointnet2_modules, "No
  downsampling"), so below 16,384 the copies of the budget's padding become centres; above, D-FPS keeps distinct points
  first.
- identity (bug_prevention_checklist rule 8): over --identity_frames strided frames, (a) the O block with the swap key at
  its identity setting (RANGE_KEEP, every rate 1) gives O's points (order included) and gt_boxes exactly, augmentation
  and budget on, np.random seeded per frame for both; (b) for P, L and C1 (augmentation and budget off) the row's points are
  a subset of O's, and its gt_boxes equal O's boxes that hold >= 1 of the row's points, in O's order.
Exit 1 on any failure.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = 'cfgs/da-ieee-access-analysis/item98/'
CFGS = {'O': A + 'iassd-x4-sourceonly-recount-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
        'P': A + 'iassd-x4-ringpattern-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
        'L': A + 'iassd-x4-latcount-pb-kitti2kitti-fovcrop-noros-zshift.yaml',
        'C1': A + 'iassd-x4-density-pb-kitti2kitti-fovcrop-noros-zshift.yaml'}
PATTERN_JSON = '/home/koyama/data/factorswap_s2/kitti_pattern_rates.json'
STATS_JSON = '/home/koyama/data/factorswap_s2/stats.json'
NUSCENES_PER_FRAME = 24719          # stats.json range_keep nuscenes_total, rounded (31414's config header)
BAND_FRAME, BAND_BIN, MIN_SHARE = (0.9, 1.1), (0.8, 1.25), 0.01
NPOINTS = (16384, 4096)             # the x4 NPOINT_LIST's D-FPS layers 1 and 2
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------ pure functions
def sa_layers(budget, distinct, npoints=NPOINTS):
    """[(centres, duplicate centres)] of the D-FPS layers for one frame entering the network as `budget` rows holding
    `distinct` distinct positions. pointnet2_modules: an input of <= npoint rows is taken whole (copies included);
    otherwise D-FPS picks min(npoint, distinct) distinct positions before any copy."""
    out, rows, d = [], int(budget), int(min(distinct, budget))
    for m in npoints:
        if rows <= m:
            out.append((rows, rows - d))
        else:
            kept = min(m, d)
            out.append((m, m - kept))
            rows, d = m, kept
    return out


def ratio_band(num, den, band, min_share, den_total=None):
    """(total ratio, [(bin, ratio)] of the bins holding >= min_share of den, bins outside band, total inside band)."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    tot = num.sum() / max(den.sum(), 1e-12)
    share = den / max(den.sum() if den_total is None else den_total, 1e-12)
    bins = [(b, num[b] / den[b]) for b in range(len(den)) if share[b] >= min_share and den[b] > 0]
    bad = [(b, r) for b, r in bins if not band[0] <= r <= band[1]]
    return tot, bins, bad, band[0] <= tot <= band[1]


def rel_bins(got, want, tol, min_share):
    """Bins holding >= min_share of `want` whose |got / want - 1| > tol, as [(bin, got, want)]."""
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    share = want / max(want.sum(), 1e-12)
    return [(b, got[b], want[b]) for b in range(len(want))
            if share[b] >= min_share and want[b] > 0 and abs(got[b] / want[b] - 1) > tol]


def derived_rate(full, kept):
    """kitti_pattern_count_rates.py's rate: kept / full per bin, capped at 1, 1 where no full-scan point, 4 decimals."""
    full, kept = np.asarray(full, dtype=np.float64), np.asarray(kept, dtype=np.float64)
    rate = np.where(full > 0, np.minimum(kept / np.maximum(full, 1), 1.0), 1.0)
    return [round(float(r), 4) for r in rate]


# ------------------------------------------------------------------------------------------------ dataset plumbing
_S = {}


def _pool_map(fn, items, workers):
    if workers <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    chunks = [items[k::workers] for k in range(workers)]
    with mp.get_context('fork').Pool(workers) as pool:
        parts = pool.map(_chunk, [(fn, c) for c in chunks])
    out = {}
    for c, p in zip(chunks, parts):
        out.update(dict(zip(c, p)))
    return [out[x] for x in items]


def _chunk(args):
    fn, items = args
    return [fn(x) for x in items]


def load_cfg(path):
    import contextlib
    import io
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def build(cfg, block, training=True, fov=None, budget_off=False):
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    import logging
    blk = copy.deepcopy(block)
    if fov is not None:
        blk.FOV_POINTS_ONLY = fov
    if budget_off:
        for s in blk.DATA_PROCESSOR:
            if s['NAME'] == 'sample_points':
                s['NUM_POINTS'] = {'train': -1, 'test': -1}
    log = logging.getLogger('item98_kitti_cal'); log.setLevel(logging.WARNING)
    ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=log, training=training, model_ontology=cfg.get('ONTOLOGY', None))
    return ds, blk


def budget_of(block):
    s = [x for x in block.DATA_PROCESSOR if x['NAME'] == 'sample_points']
    return int(s[0]['NUM_POINTS']['train']) if len(s) == 1 else None


def strided(n, frames):
    return list(range(0, n, max(1, n // frames)))[:frames]


# ------------------------------------------------------------------------------------------------ parts
def _pattern_frame(k):
    from pcdet.datasets.kitti import kitti_factor_swap as ks
    ds, swp, swl, pcr, shift, edges = (_S[x] for x in ('ds', 'swp', 'swl', 'pcr', 'shift', 'edges'))
    sid = ds.kitti_infos[k]['point_cloud']['lidar_idx']
    raw = ds.get_lidar(sid)

    def counts(points):
        p = points[:, :3].astype(np.float64) + shift
        g = np.all((p >= pcr[:3]) & (p < pcr[3:6]), axis=1)
        return np.bincount(ks.radius_bin(points[g, :2], edges), minlength=len(edges) - 1)
    return counts(raw), counts(ks.apply_points(raw, swp, sid)), counts(ks.apply_points(raw, swl, sid))


def part_pattern(cfgs, frames, workers):
    print('\n== pattern: kitti_pattern_count_rates.py\'s count with the x4 P / L swaps (360 deg, in grid)', flush=True)
    ref = json.load(open(PATTERN_JSON))
    p, l_cfg = cfgs['P'], cfgs['L']
    ds, blk = build(p, p.DATA_CONFIG)
    edges = list(ref['EDGES'])
    _S.update(ds=ds, swp=blk.TRAIN_FACTOR_SWAP, swl=l_cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP,
              pcr=np.asarray(blk.POINT_CLOUD_RANGE, dtype=np.float64),
              shift=np.asarray(blk.get('SHIFT_COOR', [0, 0, 0]), dtype=np.float64), edges=edges)
    idx = [int(i) for i in np.linspace(0, len(ds.kitti_infos) - 1, min(frames, len(ds.kitti_infos))).astype(int)]
    res = _pool_map(_pattern_frame, idx, workers)
    full = np.sum([r[0] for r in res], 0) / len(idx)
    kp = np.sum([r[1] for r in res], 0) / len(idx)
    kl = np.sum([r[2] for r in res], 0) / len(idx)
    print('    %d frames; in-grid points per frame: full %.1f, P %.1f (share %.5f), L %.1f (share %.5f)' % (
        len(idx), full.sum(), kp.sum(), kp.sum() / full.sum(), kl.sum(), kl.sum() / full.sum()))
    exact = len(idx) == ref['frames'] and edges == list(l_cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.EDGES)
    check(exact, 'pattern: %d frames as the file (%d), EDGES as the L config\'s' % (len(idx), ref['frames']))
    dfull = float(np.max(np.abs(full.round(2) - np.asarray(ref['full_per_frame']))))
    dkept = float(np.max(np.abs(kp.round(2) - np.asarray(ref['kept_per_frame']))))
    check(dfull <= 0.005 and dkept <= 0.005, 'pattern: full / lattice points per frame per bin as kitti_pattern_rates.json '
          '(max |diff| %.3f / %.3f)' % (dfull, dkept))
    share = float(np.sum([r[1] for r in res]) / np.sum([r[0] for r in res]))
    check(abs(share - ref['kept_share']) <= 1e-6, 'pattern: kept share %.6f against %.6f in the file' % (share, ref['kept_share']))
    rate = derived_rate(np.sum([r[0] for r in res], 0), np.sum([r[1] for r in res], 0))
    want = [float(x) for x in l_cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.RATE]
    diff = [b for b in range(len(want)) if abs(rate[b] - want[b]) > 1e-9]
    check(not diff, 'pattern: the rate derived from the x4 P swap equals the x4 L config\'s RATE in %d of %d bins (differ: %s)'
          % (len(want) - len(diff), len(want), diff[:8]))
    bad = rel_bins(kl, kp, 0.05, MIN_SHARE)
    tot = kl.sum() / kp.sum()
    check(abs(tot - 1) <= 0.01 and not bad, 'pattern: L / P in grid, 360 deg: total %.4f (within 1 %%), bins >= 1 %% off by '
          '> 5 %%: %s' % (tot, [(b, round(g, 1), round(w, 1)) for b, g, w in bad][:6]))
    return dict(frames=len(idx), full=full.tolist(), P=kp.tolist(), L=kl.tolist(), share_P=share, L_over_P=float(tot))


def _hist_frame(i):
    ds = _S['ds']
    pts = ds[i]['points']
    d = np.linalg.norm(pts[:, 0:2], axis=1)
    return np.histogram(np.clip(d, 0, 75.0 - 1e-4), bins=np.linspace(0, 75.0, 51))[0]


def hist_360(cfg, workers, frames):
    from pcdet.datasets.point_calibration import _augmentation_off
    ds, _ = build(cfg, cfg.DATA_CONFIG, training=True, fov=False, budget_off=True)
    _S['ds'] = ds
    idx = strided(len(ds), frames)
    with _augmentation_off(ds):
        res = _pool_map(_hist_frame, idx, workers)
    return np.sum(res, 0) / len(idx), len(idx)


def part_density(cfgs, frames, workers):
    print('\n== density: compute_range_histogram\'s count, 360 deg, x4 O and C1 blocks (crop and budget off, no augmentation)',
          flush=True)
    st = json.load(open(STATS_JSON))['range_keep']
    ho, n = hist_360(cfgs['O'], workers, frames)
    hc, _ = hist_360(cfgs['C1'], workers, frames)
    kitti = np.asarray(st['kitti_pts_per_frame'])
    d = float(np.max(np.abs(ho - kitti)))
    check(d <= 0.01, 'density: x4 O block 360 deg reproduces stats.json\'s KITTI histogram (%d frames, %.2f against %.2f points '
          'per frame, max |diff| per bin %.4f)' % (n, ho.sum(), kitti.sum(), d))
    rate = np.asarray(cfgs['C1'].DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.RATE, dtype=np.float64)
    check(np.allclose(rate, np.round(np.minimum(np.asarray(st['rate']), 10), 4)) and
          list(map(float, cfgs['C1'].DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.EDGES)) == list(map(float, st['edges'])),
          'density: the x4 C1 RATE / EDGES are stats.json\'s (rounded to 4 decimals)')
    exp = kitti * rate
    bad = rel_bins(hc, exp, 0.03, MIN_SHARE)
    check(abs(hc.sum() / exp.sum() - 1) <= 0.01 and not bad,
          'density: x4 C1 keeps %.1f points per frame against kitti x RATE %.1f (ratio %.4f); bins >= 1 %% off by > 3 %%: %s'
          % (hc.sum(), exp.sum(), hc.sum() / exp.sum(), [(b, round(g, 1), round(w, 1)) for b, g, w in bad][:6]))
    check(abs(hc.sum() / NUSCENES_PER_FRAME - 1) <= 0.01, 'density: x4 C1 %.1f points per frame against nuScenes TRAIN %d '
          '(31406, within 1 %%); kept share %.4f (31414\'s header: 0.207)' % (hc.sum(), NUSCENES_PER_FRAME, hc.sum() / ho.sum()))
    return dict(frames=n, O=ho.tolist(), C1=hc.tolist(), expected=exp.tolist())


def _crop_frame(i):
    from pcdet.datasets.kitti import kitti_factor_swap as ks
    ds, edges, pcr = _S['ds'], _S['edges'], _S['pcr']
    pts = ds[i]['points'][:, :3]
    g = np.all((pts >= pcr[:3]) & (pts < pcr[3:6]), axis=1)
    u = len(np.unique(np.ascontiguousarray(pts, dtype=np.float32), axis=0))
    nb = len(edges) - 1
    return (np.bincount(ks.radius_bin(pts[:, :2], edges), minlength=nb),
            np.bincount(ks.radius_bin(pts[g, :2], edges), minlength=nb), len(pts), u)


def part_crop(cfgs, frames, workers):
    from pcdet.datasets.point_calibration import _augmentation_off
    print('\n== crop: the IA-SSD view as trained (camera-FOV crop, no augmentation, budget removed), 1.5-m bins', flush=True)
    edges = [float(x) for x in cfgs['L'].DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.EDGES]
    out = {}
    for name in ('O', 'P', 'L', 'C1'):
        cfg = cfgs[name]
        ds, blk = build(cfg, cfg.DATA_CONFIG, training=True, budget_off=True)
        _S.update(ds=ds, edges=edges, pcr=np.asarray(blk.POINT_CLOUD_RANGE, dtype=np.float64))
        idx = strided(len(ds), frames)
        with _augmentation_off(ds):
            res = _pool_map(_crop_frame, idx, workers)
        allb = np.sum([r[0] for r in res], 0) / len(idx)
        grid = np.sum([r[1] for r in res], 0) / len(idx)
        n = np.array([r[2] for r in res]); u = np.array([r[3] for r in res])
        B = budget_of(cfg.DATA_CONFIG)
        out[name] = dict(frames=len(idx), all=allb.tolist(), grid=grid.tolist(), n_in=n.tolist(), distinct=u.tolist(), budget=B)
        print('    %-2s %d frames: points per frame %.0f (median %.0f, p99 %.0f, min %d, max %d; in grid %.0f); input duplicates '
              '%.4f' % (name, len(idx), n.mean(), np.median(n), np.percentile(n, 99), n.min(), n.max(), grid.sum(),
                        1 - u.sum() / max(n.sum(), 1)), flush=True)
        if B is not None:
            lay = np.array([[c for pair in sa_layers(B, min(uu, B)) for c in pair] for uu in u])
            print('       budget %d: frames below it %d of %d (padded), above %d (subsampled); SA layer 1: %s centres, '
                  'duplicates on %d frames (mean %.0f, max %.0f); layer 2: %s centres, duplicates on %d (mean %.0f, max %.0f)'
                  % (B, int((n < B).sum()), len(n), int((n > B).sum()), 'all %d rows' % B if B <= NPOINTS[0] else
                     'D-FPS %d' % NPOINTS[0], int((lay[:, 1] > 0).sum()), lay[:, 1].mean(), lay[:, 1].max(),
                     'all %d rows' % lay[0, 0] if lay[0, 0] <= NPOINTS[1] else 'D-FPS %d' % NPOINTS[1],
                     int((lay[:, 3] > 0).sum()), lay[:, 3].mean(), lay[:, 3].max()), flush=True)
            out[name]['sa_layers'] = lay.tolist()
    for view in ('all', 'grid'):
        tot, bins, bad, tot_ok = ratio_band(out['L'][view], out['P'][view], BAND_BIN, MIN_SHARE)
        check(tot_ok and not bad, 'crop (%s points): L / P per frame %.3f (band %s); %d bins hold >= 1 %% of P, outside %s: %s'
              % ('x,y-masked, what IA-SSD receives' if view == 'all' else 'inside the voxel grid', tot, BAND_FRAME, len(bins),
                 BAND_BIN, [(b, round(r, 3)) for b, r in bad]))
        if view == 'all':
            print('       L / P per bin: %s' % ', '.join('%d:%.2f' % (b, r) for b, r in bins), flush=True)
    rate = np.asarray(cfgs['C1'].DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.RATE, dtype=np.float64)
    o, c = np.asarray(out['O']['all']), np.asarray(out['C1']['all'])
    bad = rel_bins(c, o * rate, 0.05, MIN_SHARE)
    check(not bad, 'crop: C1 / O within 5 %% of RATE in every bin holding >= 1 %% of O (off: %s); C1 / O per frame %.4f' % (
        [(b, round(g / max(w, 1e-9), 3)) for b, g, w in bad], c.sum() / o.sum()))
    return out


def part_identity(cfgs, frames, identity_rate=1.0):
    from pcdet.datasets.point_calibration import _augmentation_off
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    print('\n== identity (rule 8): the swap key at its identity setting against O, and labels after each row\'s thinning',
          flush=True)
    o = cfgs['O']
    ds_o, _ = build(o, o.DATA_CONFIG)
    ident = copy.deepcopy(o.DATA_CONFIG)
    ident.TRAIN_FACTOR_SWAP = {'RANGE_KEEP': {'EDGES': [0.0, 75.0], 'RATE': [float(identity_rate)]}}
    ds_i, _ = build(o, ident)
    idx = strided(len(ds_o), frames)
    bad = []
    for k in idx:
        np.random.seed(k); a = ds_o[k]
        np.random.seed(k); b = ds_i[k]
        if not (np.array_equal(a['points'], b['points']) and np.array_equal(a['gt_boxes'], b['gt_boxes'])):
            bad.append(k)
    check(not bad, 'identity: O + RANGE_KEEP (every rate %g) = O on %d frames, points in order and gt_boxes exactly, '
          'augmentation and budget on (differ: %s)' % (identity_rate, len(idx), bad[:8]))
    ds_o0, _ = build(o, o.DATA_CONFIG, budget_off=True)
    for name in ('P', 'L', 'C1'):
        ds_r, _ = build(cfgs[name], cfgs[name].DATA_CONFIG, budget_off=True)
        bad, boxes, dropped, kept_share = [], 0, 0, []
        with _augmentation_off(ds_o0), _augmentation_off(ds_r):
            for k in idx:
                a, b = ds_o0[k], ds_r[k]
                pa = {tuple(x) for x in np.round(a['points'][:, :3], 4)}
                sub = all(tuple(x) in pa for x in np.round(b['points'][:, :3], 4))
                ga = np.asarray(a['gt_boxes'])
                cnt = roiaware_pool3d_utils.points_in_boxes_cpu(
                    np.ascontiguousarray(b['points'][:, :3], dtype=np.float32),
                    np.ascontiguousarray(ga[:, :7], dtype=np.float32)).sum(axis=1) if len(ga) else np.zeros(0)
                want = ga[cnt >= 1] if len(ga) else ga
                if not (sub and np.array_equal(np.asarray(b['gt_boxes']), want)):
                    bad.append(k)
                boxes += len(ga); dropped += int(len(ga) - len(want))
                kept_share.append(len(b['points']) / max(len(a['points']), 1))
        check(not bad, 'identity: %s on %d frames: its points are a subset of O\'s and its gt_boxes = O\'s boxes holding >= 1 '
              'of its points, in order (%d of %d boxes emptied by the thinning; points kept %.3f of O\'s; differ: %s)' % (
                  name, len(idx), dropped, boxes, float(np.mean(kept_share)), bad[:8]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['pattern', 'density', 'crop', 'identity'])
    ap.add_argument('--frames', type=int, default=1000)
    ap.add_argument('--crop_frames', type=int, default=1000)
    ap.add_argument('--identity_frames', type=int, default=60)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=None)
    ap.add_argument('--override', nargs='*', default=[], help='ROW=PATH: read that row from another file (wrong-input runs)')
    ap.add_argument('--identity_rate', type=float, default=1.0, help='the identity setting; != 1 only in wrong-input runs')
    a = ap.parse_args()
    for o in a.override:
        k, v = o.split('=', 1)
        assert k in CFGS, k
        CFGS[k] = v
    os.chdir(TOOLS)
    sys.path.insert(0, TOOLS)
    import _init_path  # noqa: F401
    cfgs = {k: load_cfg(v) for k, v in CFGS.items()}
    for k, v in CFGS.items():
        print('%-2s %s (budget %s)' % (k, v, budget_of(cfgs[k].DATA_CONFIG)))
    res = {}
    if 'pattern' in a.parts:
        res['pattern'] = part_pattern(cfgs, a.frames, a.workers)
    if 'density' in a.parts:
        res['density'] = part_density(cfgs, a.frames, a.workers)
    if 'crop' in a.parts:
        res['crop'] = part_crop(cfgs, a.crop_frames, a.workers)
    if 'identity' in a.parts:
        part_identity(cfgs, a.identity_frames, a.identity_rate)
    res['fails'] = FAILS
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1)
        print('wrote', a.out)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall item-98 KITTI calibration checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
