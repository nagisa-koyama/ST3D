"""Item 95's checks before any GPU evaluation (experiments_md 20261003_05 §5 item 95; bug_prevention_checklist rules 4, 8).
CPU; a Slurm CPU job from ST3D/tools inside the container, with the repo also bound at /root/ST3D (PandaSet's reader).

    python analysis/item95_checks.py [--frames 40]

Per pair (W->N, P_s->N):
  1. SCORING CONFIG: the with-intensity scoring config resolves to the pair's x, y, z scoring config (the one item 84 scored
     X with) plus intensity in both POINT_FEATURE_ENCODING blocks and DATA_CONFIG_TAR.INTENSITY_SCALE 255, nothing else.
  2. TRAINING CONFIGS: item 72's O^i (B) and swap (T) configs have the scoring config's MODEL, CLASS_NAMES, DATA_CONFIG
     POINT_FEATURE_ENCODING and POINT_CLOUD_RANGE; T resolves to B plus DATA_CONFIG.TRAIN_FACTOR_SWAP only.
  3. TEST-TIME TWIN (C, beside): -calrings equals the scoring config but for one map_intensity_to_reference step before
     voxelisation in DATA_CONFIG_TAR; its table exists and maps into [0, 1].
  4. LOADERS (rule 8): over `frames` nuScenes val frames (evaluation mode), the scoring config's target loader gives
     exactly the x, y, z, point order and labelled boxes of the x, y, z config's, plus intensity in [0, 1], not constant;
     the -calrings loader gives the same x, y, z and a mapped intensity in [0, 1]. Per-ring medians are printed beside
     the T table's nuScenes side (report only).
Any failed check gives exit 1.
"""
import argparse
import contextlib
import copy
import io
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: E402,F401

A, I = 'cfgs/da-ieee-access/', 'cfgs/da-ieee-access-intensity/'
PAIRS = {
    'w2n': dict(X=A + 'centerpoint-sourceonly-waymo.yaml', XI=I + 'centerpoint-xi-waymo2nuscenes.yaml',
                CAL=I + 'centerpoint-xi-waymo2nuscenes-calrings.yaml',
                B=A + 'centerpoint-sourceonly-waymo2waymo-xyzi.yaml',
                T='cfgs/da-ieee-access-analysis/item72/centerpoint-item72-waymo-imap.yaml',
                CTAB='/home/koyama/data/intensity_tables/waymo2nuscenes_rings.npz',
                TTAB='/home/koyama/data/intensity_tables/nuscenes2waymo_rings.npz'),
    'p2n': dict(X=A + 'centerpoint-sourceonly-pandaset.yaml', XI=I + 'centerpoint-xi-pandaspin2nuscenes.yaml',
                CAL=I + 'centerpoint-xi-pandaspin2nuscenes-calrings.yaml',
                B=A + 'centerpoint-pandaset-spin2spin-xyzi.yaml',
                T='cfgs/da-ieee-access-analysis/item72/centerpoint-item72-pandaspin-imap.yaml',
                CTAB='/home/koyama/data/intensity_tables/pandaspin2nuscenes_rings.npz',
                TTAB='/home/koyama/data/intensity_tables/nuscenes2pandaspin_rings.npz'),
}
BOOK = ('TAG', 'EXP_GROUP_PATH', '_BASE_CONFIG_')
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def plain(c):
    c = copy.deepcopy(c)
    for k in BOOK:
        c.pop(k, None)
    for blk in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        if blk in c:
            c[blk].pop('_BASE_CONFIG_', None)
    return c


def diff_keys(a, b, pre=''):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(pre + k)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff_keys(a[k], b[k], pre + k + '.')
        elif a[k] != b[k]:
            out.append(pre + k)
    return out


def scoring(p, d):
    x, xi = plain(load(d['X'])), plain(load(d['XI']))
    keys = diff_keys(x, xi)
    allowed = {'DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list', 'DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list',
               'DATA_CONFIG_TAR.POINT_FEATURE_ENCODING.used_feature_list', 'DATA_CONFIG_TAR.INTENSITY_SCALE'}
    check(set(keys) <= allowed, '%s 1: scoring config = X\'s + intensity only (differences: %s)' % (p, ', '.join(keys)))
    for blk in ('DATA_CONFIG', 'DATA_CONFIG_TAR'):
        u0, u1 = list(x[blk].POINT_FEATURE_ENCODING.used_feature_list), list(xi[blk].POINT_FEATURE_ENCODING.used_feature_list)
        check(u1 == u0 + ['intensity'], '%s 1: %s used features %s -> %s' % (p, blk, u0, u1))
    check(xi.DATA_CONFIG_TAR.get('INTENSITY_SCALE') == 255.0, '%s 1: nuScenes INTENSITY_SCALE 255' % p)


def training(p, d):
    xi, b, t = plain(load(d['XI'])), plain(load(d['B'])), plain(load(d['T']))
    for name, c in (('B', b), ('T', t)):
        for k in ('MODEL', 'CLASS_NAMES'):
            check(c[k] == xi[k], '%s 2: %s %s equals the scoring config\'s' % (p, name, k))
        for k in ('POINT_FEATURE_ENCODING', 'POINT_CLOUD_RANGE'):
            check(c.DATA_CONFIG[k] == xi.DATA_CONFIG[k], '%s 2: %s DATA_CONFIG.%s equals the scoring config\'s' % (p, name, k))
    keys = diff_keys(b, t)
    check(keys and all(k.startswith('DATA_CONFIG.TRAIN_FACTOR_SWAP') for k in keys),
          '%s 2: T = B + DATA_CONFIG.TRAIN_FACTOR_SWAP only (%s)' % (p, ', '.join(keys)))
    tab = t.DATA_CONFIG.TRAIN_FACTOR_SWAP.INTENSITY_MAP.TABLES.replace('/storage/', '/home/koyama/data/')
    check(tab == d['TTAB'], '%s 2: T trained with %s' % (p, tab))


def twin(p, d):
    xi, ct = plain(load(d['XI'])), plain(load(d['CAL']))
    pa, pb = xi.DATA_CONFIG_TAR.pop('DATA_PROCESSOR'), ct.DATA_CONFIG_TAR.pop('DATA_PROCESSOR')
    check(xi == ct, '%s 3: -calrings equals the scoring config outside DATA_CONFIG_TAR.DATA_PROCESSOR' % p)
    names = [s['NAME'] for s in pb]
    k = names.index('map_intensity_to_reference') if 'map_intensity_to_reference' in names else -1
    rest = [s for j, s in enumerate(pb) if j != k]
    check(k >= 0 and names[k + 1] == 'transform_points_to_voxels' and rest == list(pa),
          '%s 3: one map step before voxelisation, the other steps equal' % p)
    host = pb[k]['TABLES'].replace('/storage/', '/home/koyama/data/') if k >= 0 else ''
    check(host == d['CTAB'] and os.path.exists(host), '%s 3: table %s exists' % (p, host))
    if os.path.exists(host):
        t = np.load(host)
        check(np.all((t['to_q'] >= 0) & (t['to_q'] <= 1)), '%s 3: every mapped quantile in [0, 1]' % p)


def build(cfg, logger):
    from pcdet.datasets import build_dataloader
    with contextlib.redirect_stdout(io.StringIO()):
        ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                    workers=0, logger=logger, training=False, model_ontology=cfg.get('ONTOLOGY'))
    return ds


def ring_medians(points, edges):
    r = np.linalg.norm(points[:, 0:2], axis=1)
    idx = np.clip(np.searchsorted(edges, r, side='right') - 1, 0, len(edges) - 2)
    return [float(np.median(points[idx == j, 3])) if np.any(idx == j) else float('nan') for j in range(len(edges) - 1)]


def loaders(p, d, frames, logger):
    cx, ci, cc = load(d['X']), load(d['XI']), load(d['CAL'])
    dx, di, dc = build(cx, logger), build(ci, logger), build(cc, logger)
    sel = np.unique(np.linspace(0, len(dx) - 1, frames).astype(int))
    n, raw, mapped, pts = 0, [], [], []
    for i in sel:
        a, b, c = dx[int(i)], di[int(i)], dc[int(i)]
        pa, pb, pc = a['points'], b['points'], c['points']
        same = pa.shape[0] == pb.shape[0] == pc.shape[0] and np.array_equal(pa[:, :3], pb[:, :3]) and \
            np.array_equal(pa[:, :3], pc[:, :3])
        if not same or pb.shape[1] != pa.shape[1] + 1:
            check(False, '%s 4: frame %d: points differ (%s, %s, %s)' % (p, i, pa.shape, pb.shape, pc.shape))
            return
        if not (np.array_equal(a.get('gt_boxes'), b.get('gt_boxes')) and np.array_equal(a.get('gt_boxes'), c.get('gt_boxes'))):
            check(False, '%s 4: frame %d: labelled boxes differ' % (p, i))
            return
        raw.append(pb[:, 3]); mapped.append(pc[:, 3]); pts.append(pb[:, :4]); n += pa.shape[0]
    r, mp = np.concatenate(raw), np.concatenate(mapped)
    check(True, '%s 4: %d val frames, %d points: x, y, z, order and boxes identical in X, B / T and C loaders' % (p, len(sel), n))
    check(r.min() >= 0 and r.max() <= 1 and r.std() > 0, '%s 4: raw intensity in [%.3f, %.3f], std %.3f' % (
        p, r.min(), r.max(), r.std()))
    check(mp.min() >= 0 and mp.max() <= 1 and mp.std() > 0, '%s 4: test-time mapped intensity in [%.3f, %.3f], std %.3f' % (
        p, mp.min(), mp.max(), mp.std()))
    t = np.load(d['TTAB'])
    edges = np.asarray(t['edges'], dtype=np.float64)
    med = ring_medians(np.concatenate(pts), edges)
    tq = np.asarray(t['to_q'])
    tab = [float(np.interp(0.5, np.linspace(0, 1, tq.shape[1]), tq[j])) for j in range(tq.shape[0])]
    print('    [report] %s: nuScenes val intensity median per ring %s; T table nuScenes side %s' % (
        p, ' '.join('%.3f' % v for v in med), ' '.join('%.3f' % v for v in tab)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=40)
    a = ap.parse_args()
    os.chdir(TOOLS)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    for p, d in PAIRS.items():
        print('== %s' % p, flush=True)
        scoring(p, d)
        training(p, d)
        twin(p, d)
        loaders(p, d, a.frames, logger)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
