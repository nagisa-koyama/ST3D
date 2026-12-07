"""Item 98's x4 PandarGT rows P / L / C1: the thinning each row trains with, against the CenterPoint cell it twins (item 73
rows 1-3), and the identity forms of the three swap keys (experiments_md 20261003_05 §5 item 98; ANALYSIS: TRAIN labels are
read for the box counts; CPU, minutes). From ST3D/tools inside the container:

    python analysis/item98_pandargt_calibration_check.py [--parts density lattice changes identity] [--workers 8]
        [--identity_frames 40] [--out JSON]
        [--override ROW=PATH ...] [--identity_scale 1.0]      # wrong-input runs only: the checks must then fail

The CenterPoint PandarGT cells (C1 37723, P 37743, L 37748) thin with FIXED values (TRAIN_FACTOR_SWAP), so their logs hold no
calibration line; the values and their effect were measured by item 73's pre-launch job 37529 (analysis/item73_flash_stats.py
-> /home/koyama/data/item73/stats.json; analysis/item73_checks.py -> /home/koyama/data/item73/prelaunch.txt). Each part
reproduces one of them through the IA-SSD configs' own loaders:

- density: item73_flash_stats.py's view (training loader, augmentation off, before prepare_data; points inside
  POINT_CLOUD_RANGE and the 60-deg cone, 10-m horizontal-radius bins; TRAIN frames range(0, n, 2) and the 40 lattice
  frames, 2,461 of 4,880). The x4 O block must
  reproduce stats.json's PandarGT histogram (per bin within 0.01 points per frame). The x4 C1 block in the same view keeps
  PandarGT x RATE per bin (bins holding >= 1 % of the expected points within 3 %), lands within 1 % of nuScenes' in-cone
  points per frame (stats.json, 2,813 nuScenes TRAIN frames), and its kept share is within 0.005 of stats.json's 0.0901.
- lattice: on stats.json's 40 lattice frames (linspace(0, n - 1, 40)), (a) lattice_swap's LATTICE_THIN with stats.json's
  UNROUNDED origin applied to the x4 O view reproduces stats.json's P points per frame and its in-cone histogram exactly
  (within 1e-6): the O view is the view the values were derived on; (b) the x4 P row's own loader (origin rounded to 4
  decimals, as the CenterPoint cell's config) keeps points per frame within 0.5 % of that, every bin holding >= 1 % within
  1 %; (c) the x4 L row's loader keeps, per frame and 10-m bin, EXACTLY the P row's count (all points, before prepare_data);
  (d) the P and L rows' points are rows of O's, unchanged and in O's order (the swaps only drop rows).
- changes: item73_checks.py's CHANGES view (augmentation off, through prepare_data, strided 10 TRAIN frames) with the
  budget and the IA-SSD recount removed (CenterPoint's chain: range mask and the zero-point filter): positive boxes O / C1 /
  P / L must equal 37529's 174 / 97 / 136 / 138 (prelaunch.txt). With the recount, and at each block's own budget, the
  counts are printed beside (padding keeps every point of a frame below the budget).
- identity (bug_prevention_checklist rule 8): over --identity_frames strided TRAIN frames, (a) the x4 O block with each swap
  key at its identity form (RANGE_KEEP every rate 1; LATTICE_THIN KEEP_ALL; LATTICE_COUNT FULL) gives O's points (order
  included) and gt_boxes exactly, augmentation and budget on, np.random seeded per frame for both; (b) for P, L and C1
  (augmentation and budget off) every row of the row's points is a row of O's (the training-mode shuffle reorders both),
  and its gt_boxes equal O's boxes that hold >= 1 of the row's points, in O's order.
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
CFGS = {'O': A + 'iassd-x4-oracle-pb-pandargt.yaml',
        'P': A + 'iassd-x4-lattice-pb-pandargt.yaml',
        'L': A + 'iassd-x4-latcount-pb-pandargt.yaml',
        'C1': A + 'iassd-x4-density-pb-pandargt.yaml'}
STATS_JSON = '/home/koyama/data/item73/stats.json'
PRELAUNCH_POSITIVES = {'O': 174, 'C1': 97, 'P': 136, 'L': 138}   # /home/koyama/data/item73/prelaunch.txt (37529), CHANGES
CONE_HALF = 30.0
MIN_SHARE = 0.01
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------ pure functions
def in_cone(xy, half=CONE_HALF):
    """item73_flash_stats.in_cone: |atan2(y, x)| < half and x > 0, about the loader origin."""
    return (np.abs(np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))) < half) & (xy[:, 0] > 0)


def in_pcr(pts, pcr):
    """item73_flash_stats.in_pcr: closed box on x, y, z."""
    return ((pts[:, 0] >= pcr[0]) & (pts[:, 0] <= pcr[3]) & (pts[:, 1] >= pcr[1]) & (pts[:, 1] <= pcr[4])
            & (pts[:, 2] >= pcr[2]) & (pts[:, 2] <= pcr[5]))


def cone_hist(pts, pcr, edges):
    m = in_pcr(pts, pcr) & in_cone(pts[:, :2])
    return np.histogram(np.hypot(pts[m, 0], pts[m, 1]), bins=edges)[0]


def rel_bins(got, want, tol, min_share=MIN_SHARE):
    """Bins holding >= min_share of `want` whose |got / want - 1| > tol, as [(bin, got, want)]."""
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    share = want / max(want.sum(), 1e-12)
    return [(b, float(got[b]), float(want[b])) for b in range(len(want))
            if share[b] >= min_share and want[b] > 0 and abs(got[b] / want[b] - 1) > tol]


def rows_kept_whole(o, s):
    """Every row of s is a row of o, in o's order (item73_checks.rows_kept_whole)."""
    if len(s) > len(o):
        return False
    oi = {row.tobytes(): j for j, row in enumerate(o)}
    js = [oi.get(row.tobytes(), -1) for row in s]
    return all(j >= 0 for j in js) and all(b > a for a, b in zip(js, js[1:]))


def identity_swap(key, sub):
    """The identity form of one swap key (item73_checks.identity_form), from the row's own values."""
    sub = copy.deepcopy(dict(sub))
    if key == 'RANGE_KEEP':
        sub['RATE'] = [1.0] * len(sub['RATE'])
    elif key == 'LATTICE_THIN':
        sub['KEEP_ALL'] = True
    elif key == 'LATTICE_COUNT':
        sub['FULL'] = True
    else:
        raise ValueError(key)
    return {key: sub}


# ------------------------------------------------------------------------------------------------ dataset plumbing
_S = {}


def _pool_map(fn, items, workers):
    if workers <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(workers) as pool:
        return pool.map(fn, items, chunksize=max(1, len(items) // (4 * workers)))


def load_cfg(path):
    import contextlib
    import io
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def build(cfg, block, training=True, aug_off=False, raw=False, budget_off=False):
    """The block's dataset. aug_off: no augmentation; raw: __getitem__ stops before prepare_data (item73_flash_stats' view);
    budget_off: every sample_points NUM_POINTS -1."""
    import contextlib
    import io
    import logging
    from pcdet.datasets import build_dataloader
    blk = copy.deepcopy(block)
    if budget_off:
        for s in blk.DATA_PROCESSOR:
            if s['NAME'] == 'sample_points':
                s['NUM_POINTS'] = {'train': -1, 'test': -1}
    log = logging.getLogger('item98_pgt_cal'); log.setLevel(logging.WARNING)
    with contextlib.redirect_stdout(io.StringIO()):
        ds, _, _ = build_dataloader(dataset_cfg=blk, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                    logger=log, training=training, model_ontology=cfg.get('ONTOLOGY', None))
    if aug_off:
        ds.data_augmentor.data_augmentor_queue = []
    if raw:
        ds.prepare_data = lambda data_dict: data_dict
    return ds


def budget_of(block):
    s = [x for x in block.DATA_PROCESSOR if x['NAME'] == 'sample_points']
    return int(s[0]['NUM_POINTS']['train']) if len(s) == 1 else None


def density_frames(n, stride, lat_frames):
    """item73_flash_stats.run's frames: range(0, n, stride) united with the lattice frames linspace(0, n - 1, lat_frames)."""
    return sorted(set(range(0, n, stride)) | set(np.linspace(0, n - 1, lat_frames).astype(int).tolist()))


def strided10(n, k):
    """item73_checks.strided: np.unique(linspace(0, n - 1, k))."""
    return [int(i) for i in np.unique(np.linspace(0, n - 1, k).astype(int))]


# ------------------------------------------------------------------------------------------------ parts
def _hist_frame(i):
    ds = _S['ds']
    return cone_hist(ds[i]['points'], ds.point_cloud_range, _S['edges'])


def part_density(cfgs, stats, workers):
    print('\n== density: item73_flash_stats.py\'s view (augmentation off, before prepare_data, in range and in the 60-deg '
          'cone, 10-m bins), x4 O and C1 blocks', flush=True)
    edges = list(stats['edges'])
    out = {}
    for name in ('O', 'C1'):
        ds = build(cfgs[name], cfgs[name].DATA_CONFIG, aug_off=True, raw=True)
        _S.update(ds=ds, edges=edges)
        idx = density_frames(len(ds), int(stats['pandargt']['stride']), int(stats['pandargt']['lattice']['frames']))
        h = np.sum(_pool_map(_hist_frame, idx, workers), 0) / len(idx)
        out[name] = dict(frames=len(idx), hist=h.tolist())
        print('    %-2s %d of %d frames: in-cone points per frame %.1f (%s)' % (
            name, len(idx), len(ds), h.sum(), ', '.join('%.1f' % x for x in h)), flush=True)
    gt = np.asarray(stats['pandargt']['density_mean_per_frame'])
    nus = np.asarray(stats['nuscenes']['density_mean_per_frame'])
    ho, hc = np.asarray(out['O']['hist']), np.asarray(out['C1']['hist'])
    d = float(np.max(np.abs(ho - gt)))
    check(out['O']['frames'] == stats['pandargt']['frames'] and d <= 0.01,
          'density: x4 O block reproduces stats.json\'s PandarGT histogram (%d frames as %d; %.2f against %.2f in-cone points '
          'per frame, max |diff| per bin %.4f)' % (out['O']['frames'], stats['pandargt']['frames'], ho.sum(), gt.sum(), d))
    rate = np.asarray(cfgs['C1'].DATA_CONFIG.TRAIN_FACTOR_SWAP.RANGE_KEEP.RATE, dtype=np.float64)
    exp = gt * rate
    bad = rel_bins(hc, exp, 0.03)
    check(not bad, 'density: x4 C1 keeps PandarGT x RATE per bin (%.1f against %.1f points per frame; bins >= 1 %% off by '
          '> 3 %%: %s)' % (hc.sum(), exp.sum(), [(b, round(g, 1), round(w, 1)) for b, g, w in bad]))
    check(abs(hc.sum() / nus.sum() - 1) <= 0.01, 'density: x4 C1 %.1f in-cone points per frame against nuScenes TRAIN %.1f '
          '(stats.json, within 1 %%)' % (hc.sum(), nus.sum()))
    share = hc.sum() / ho.sum()
    check(abs(share - stats['density']['kept_share']) <= 0.005, 'density: kept share %.4f against %.4f in stats.json (37529)'
          % (share, stats['density']['kept_share']))
    out['kept_share'] = float(share)
    return out


def _lattice_frame(i):
    from pcdet.datasets import lattice_swap as ls
    o, p, l_ = _S['o'], _S['p'], _S['l']
    edges, sub = _S['edges'], _S['sub']
    po = o[i]['points']
    keep = ls.lattice_keep_mask(po, sub)
    pr, lr = p[i]['points'], l_[i]['points']
    pcr = o.point_cloud_range
    return dict(ref_n=int(keep.sum()), ref_hist=cone_hist(po[keep], pcr, edges).tolist(),
                p_n=len(pr), p_hist=cone_hist(pr, pcr, edges).tolist(),
                p_bins=np.histogram(np.hypot(pr[:, 0], pr[:, 1]), bins=edges)[0].tolist(),
                l_bins=np.histogram(np.hypot(lr[:, 0], lr[:, 1]), bins=edges)[0].tolist(), l_n=len(lr),
                whole=bool(rows_kept_whole(po, pr) and rows_kept_whole(po, lr)))


def part_lattice(cfgs, stats, workers):
    print('\n== lattice: stats.json\'s 40 lattice frames; P by the stats origin on the O view, the P and L rows\' loaders',
          flush=True)
    lat = stats['pandargt']['lattice']
    sub = dict(lat['params'], ORIGIN=list(stats['pandargt']['origin_loader_frame']))
    o = build(cfgs['O'], cfgs['O'].DATA_CONFIG, aug_off=True, raw=True)
    p = build(cfgs['P'], cfgs['P'].DATA_CONFIG, aug_off=True, raw=True)
    l_ = build(cfgs['L'], cfgs['L'].DATA_CONFIG, aug_off=True, raw=True)
    edges = list(cfgs['L'].DATA_CONFIG.TRAIN_FACTOR_SWAP.LATTICE_COUNT.EDGES)
    _S.update(o=o, p=p, l=l_, edges=edges, sub=sub)
    idx = sorted(set(np.linspace(0, len(o) - 1, int(lat['frames'])).astype(int).tolist()))
    res = _pool_map(_lattice_frame, idx, workers)
    ref_n = float(np.mean([r['ref_n'] for r in res]))
    ref_h = np.mean([r['ref_hist'] for r in res], 0)
    d = float(np.max(np.abs(ref_h - np.asarray(lat['p_density_mean_per_frame']))))
    check(len(idx) == lat['frames'] and abs(ref_n - lat['p_points_per_frame']) <= 1e-6 and d <= 1e-6,
          'lattice (a): LATTICE_THIN with the unrounded origin on the x4 O view reproduces stats.json: %d frames, %.3f points '
          'per frame against %.3f, in-cone histogram max |diff| %.2e' % (len(idx), ref_n, lat['p_points_per_frame'], d))
    p_n = float(np.mean([r['p_n'] for r in res]))
    p_h = np.mean([r['p_hist'] for r in res], 0)
    bad = rel_bins(p_h, ref_h, 0.01)
    check(abs(p_n / ref_n - 1) <= 0.005 and not bad,
          'lattice (b): the x4 P row\'s loader keeps %.1f points per frame against %.1f (ratio %.5f, within 0.5 %%); in-cone '
          'bins >= 1 %% off by > 1 %%: %s' % (p_n, ref_n, p_n / ref_n, [(b, round(g, 1), round(w, 1)) for b, g, w in bad]))
    exact = [i for i, r in zip(idx, res) if r['p_bins'] != r['l_bins']]
    check(not exact, 'lattice (c): the x4 L row keeps the P row\'s count per frame and 10-m bin exactly on %d of %d frames '
          '(L %.1f, P %.1f points per frame; differ: %s)' % (len(idx) - len(exact), len(idx),
                                                            np.mean([r['l_n'] for r in res]), p_n, exact[:8]))
    whole = sum(r['whole'] for r in res)
    check(whole == len(idx), 'lattice (d): the P and L rows\' kept points are O\'s rows, unchanged and in O\'s order, on %d of '
          '%d frames' % (whole, len(idx)))
    return dict(frames=len(idx), ref_points=ref_n, ref_hist=ref_h.tolist(), P_points=p_n, P_hist=p_h.tolist())


def without_recount(block):
    b = copy.deepcopy(block)
    b.DATA_PROCESSOR = [x for x in b.DATA_PROCESSOR if x['NAME'] != 'drop_empty_gt_boxes']
    return b


def part_changes(cfgs):
    print('\n== changes: item73_checks.py\'s CHANGES view (augmentation off, through prepare_data, 10 strided TRAIN frames), '
          'positive boxes', flush=True)
    out = {}
    for name in ('O', 'C1', 'P', 'L'):
        cfg = cfgs[name]
        row = {}
        for tag, blk, boff in (('CenterPoint view', without_recount(cfg.DATA_CONFIG), True),
                               ('recount, budget off', cfg.DATA_CONFIG, True), ('own budget', cfg.DATA_CONFIG, False)):
            ds = build(cfg, blk, aug_off=True, budget_off=boff)
            idx = strided10(len(ds), 10)
            pos = 0
            for i in idx:
                np.random.seed(i)
                pos += int((ds[i]['gt_boxes'][:, -1] > 0).sum())
            row[tag] = pos
        out[name] = row
        print('    %-2s positives: %d in the CenterPoint view (budget and recount off), %d with the recount, %d at the '
              'block\'s own budget %s' % (name, row['CenterPoint view'], row['recount, budget off'], row['own budget'],
                                         budget_of(cfg.DATA_CONFIG)), flush=True)
    got = {k: v['CenterPoint view'] for k, v in out.items()}
    check(got == PRELAUNCH_POSITIVES, 'changes: positives in the CenterPoint view %s against 37529\'s CenterPoint counts %s'
          % (got, PRELAUNCH_POSITIVES))
    return out


def part_identity(cfgs, frames, identity_scale=1.0):
    print('\n== identity (rule 8): each swap key at its identity form on the x4 O block, and labels after each row\'s '
          'thinning', flush=True)
    o = cfgs['O']
    ds_o = build(o, o.DATA_CONFIG)
    idx = list(range(0, len(ds_o), max(1, len(ds_o) // frames)))[:frames]
    for name, key in (('C1', 'RANGE_KEEP'), ('P', 'LATTICE_THIN'), ('L', 'LATTICE_COUNT')):
        ident = copy.deepcopy(o.DATA_CONFIG)
        swap = identity_swap(key, cfgs[name].DATA_CONFIG.TRAIN_FACTOR_SWAP[key])
        if identity_scale != 1.0 and key == 'RANGE_KEEP':      # wrong-input runs only
            swap[key]['RATE'] = [identity_scale] * len(swap[key]['RATE'])
        ident.TRAIN_FACTOR_SWAP = swap
        ds_i = build(o, ident)
        bad = []
        for k in idx:
            np.random.seed(k); a = ds_o[k]
            np.random.seed(k); b = ds_i[k]
            if not (a['points'].shape == b['points'].shape and np.array_equal(a['points'], b['points'])
                    and np.array_equal(a['gt_boxes'], b['gt_boxes'])):
                bad.append(k)
        check(not bad, 'identity: O + %s at its identity form = O on %d frames, points in order and gt_boxes exactly, '
              'augmentation and budget on (differ: %s)' % (key, len(idx), bad[:8]))
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    ds_o0 = build(o, o.DATA_CONFIG, aug_off=True, budget_off=True)
    for name in ('P', 'L', 'C1'):
        ds_r = build(cfgs[name], cfgs[name].DATA_CONFIG, aug_off=True, budget_off=True)
        bad, boxes, dropped, kept = [], 0, 0, []
        for k in idx:
            np.random.seed(k); a = ds_o0[k]
            np.random.seed(k); b = ds_r[k]
            ga = np.asarray(a['gt_boxes'])
            # training mode shuffles the rows, so the subset is checked as a set of rows
            pa = {r.tobytes() for r in np.ascontiguousarray(a['points'])}
            sub = all(r.tobytes() in pa for r in np.ascontiguousarray(b['points']))
            cnt = roiaware_pool3d_utils.points_in_boxes_cpu(
                np.ascontiguousarray(b['points'][:, :3], dtype=np.float32),
                np.ascontiguousarray(ga[:, :7], dtype=np.float32)).sum(axis=1) if len(ga) else np.zeros(0)
            want = ga[cnt >= 1] if len(ga) else ga
            if not (sub and np.array_equal(np.asarray(b['gt_boxes']), want)):
                bad.append(k)
            boxes += len(ga); dropped += int(len(ga) - len(want))
            kept.append(len(b['points']) / max(len(a['points']), 1))
        check(not bad, 'identity: %s on %d frames: its points are rows of O\'s and its gt_boxes = O\'s boxes holding >= 1 of '
              'its points, in order (%d of %d boxes emptied by the thinning; points kept %.4f of O\'s; differ: %s)' % (
                  name, len(idx), dropped, boxes, float(np.mean(kept)), bad[:8]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['density', 'lattice', 'changes', 'identity'])
    ap.add_argument('--identity_frames', type=int, default=40)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=None)
    ap.add_argument('--override', nargs='*', default=[], help='ROW=PATH: read that row from another file (wrong-input runs)')
    ap.add_argument('--identity_scale', type=float, default=1.0,
                    help='RANGE_KEEP\'s identity rate; != 1 only in wrong-input runs')
    a = ap.parse_args()
    for o in a.override:
        k, v = o.split('=', 1)
        assert k in CFGS, k
        CFGS[k] = v
    os.chdir(TOOLS)
    sys.path.insert(0, TOOLS)
    import _init_path  # noqa: F401
    stats = json.load(open(STATS_JSON))
    cfgs = {k: load_cfg(v) for k, v in CFGS.items()}
    for k, v in CFGS.items():
        print('%-2s %s (budget %s)' % (k, v, budget_of(cfgs[k].DATA_CONFIG)))
    res = {}
    if 'density' in a.parts:
        res['density'] = part_density(cfgs, stats, a.workers)
    if 'lattice' in a.parts:
        res['lattice'] = part_lattice(cfgs, stats, a.workers)
    if 'changes' in a.parts:
        res['changes'] = part_changes(cfgs)
    if 'identity' in a.parts:
        part_identity(cfgs, a.identity_frames, a.identity_scale)
    res['fails'] = FAILS
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1)
        print('wrote', a.out)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall item-98 PandarGT calibration checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
