"""Item 103 pre-launch checks (experiments_md 20261003_05 §5 item 103): LiDAR Distillation's data step alone at the
published Waymo -> nuScenes density, 16* (centerpoint-ldbeam16star-toponly-recount-waymo2nuscenes), against 27937's
32-row data step, the lattice row 27807 and the density control 27850. CPU.

    python analysis/item103_ld16_data_check.py dump <code_root | HEAD> <cfg> <n_frames> <out.npz>
    python analysis/item103_ld16_data_check.py compare <a.npz> <b.npz>
    python analysis/item103_ld16_data_check.py check <n_frames> [n_identity_frames]

dump / compare: one training sample per frame (frames strided over the infos, np.random / random seeded 1000 + i before
each), points as a sorted set and gt_boxes, built by the pcdet under <code_root> (an extracted old commit) or the live
tree (HEAD). compare exits 1 unless every frame is equal: the old commit's data path equals HEAD's (checklist rule 8).
A paired config (BEAM_DISTILL without STUDENT_ONLY) stores both streams.

check:
1. resolved configs: the new config differs from 27937's only in BEAM_RATIO 2 -> 4 and BIN_RATIO 1 -> 2;
2. identity (>= 40 frames): the new config's points equal stage 2's (38434) STUDENT stream at the same random state, and
   its gt_boxes equal that stream's positive boxes holding >= 1 of its points (the recount) plus its non-positive boxes;
3. points per sample after the processor: the new row, 27937's 32-row step, the lattice row 27807 and the density control
   27850, on the same frames and random states;
4. Car training boxes: share the recount drops; none left with 0 points;
5. loader seconds per sample.
Exit 1 if 1, 2 or 4 fails.
"""
import inspect
import os
import random
import sys
import time

import numpy as np

NEW = 'cfgs/da-ieee-access/centerpoint-ldbeam16star-toponly-recount-waymo2nuscenes.yaml'
LD32 = 'cfgs/da-ieee-access/centerpoint-ldbeam-toponly-recount-waymo2nuscenes.yaml'
STAGE2 = 'cfgs/da-ieee-access/centerpoint-distill-stage2-waymo2nuscenes.yaml'
LATTICE = 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml'
DENSITY = 'cfgs/da-ieee-access/centerpoint-global-toponly-recount-waymo2nuscenes.yaml'


def use_code(root):
    if root == 'HEAD':
        sys.path.insert(0, '.')
        import _init_path  # noqa: F401
        root = os.path.abspath('..')
    else:
        sys.path.insert(0, os.path.abspath(root))
    import pcdet
    assert os.path.abspath(pcdet.__file__).startswith(os.path.abspath(root) + os.sep), (pcdet.__file__, root)
    print('pcdet from %s' % os.path.dirname(pcdet.__file__))


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    cfg = EasyDict()
    cfg_from_yaml_file(path, cfg)
    return cfg


def dataset(cfg):
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    kw = dict(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
              logger=common_utils.create_logger(), training=True)
    if 'model_ontology' in inspect.signature(build_dataloader).parameters:
        kw['model_ontology'] = cfg.get('ONTOLOGY')
    ds, _, _ = build_dataloader(**kw)
    return ds


def frames(ds, n):
    step = max(1, len(ds.infos) // n)
    return list(range(0, len(ds.infos), step))[:n]


def sample(ds, i, seed):
    np.random.seed(seed)
    random.seed(seed)
    out = ds[i]
    return out if isinstance(out, tuple) else (out,)


def as_set(points):
    p = np.asarray(points, dtype=np.float64)
    return p[np.lexsort(p.T[::-1])]


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + '.'))
        else:
            out[prefix + k] = v
    return out


def count_in(points, boxes):
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    c = np.zeros(len(boxes), dtype=np.int64)
    valid = (boxes[:, 3:6] > 1e-3).all(axis=1) if len(boxes) else np.zeros(0, dtype=bool)
    if valid.any() and len(points):
        c[valid] = roiaware_pool3d_utils.points_in_boxes_cpu(
            np.ascontiguousarray(points[:, :3], dtype=np.float32),
            np.ascontiguousarray(boxes[valid, :7], dtype=np.float32)).sum(1)
    return c


def dump(root, cfg_path, n, out):
    use_code(root)
    ds = dataset(load(cfg_path))
    idx = frames(ds, n)
    arrays = {'frames': np.array(idx)}
    for i in idx:
        for s, d in enumerate(sample(ds, i, 1000 + i)):
            arrays['p%d_%d' % (i, s)] = as_set(d['points'])
            arrays['b%d_%d' % (i, s)] = np.asarray(d['gt_boxes'], dtype=np.float64)
    np.savez_compressed(out, **arrays)
    print('dumped %d frames of %s to %s' % (len(idx), cfg_path, out))
    return 0


def compare(a, b):
    x, y = np.load(a), np.load(b)
    keys = sorted(set(x.files) | set(y.files))
    missing = [k for k in keys if k not in x.files or k not in y.files]
    same = [k for k in keys if k not in missing and np.array_equal(x[k], y[k])]
    n = len(x['frames'])
    print('compare %s vs %s: %d frames, %d / %d arrays equal, %d missing'
          % (os.path.basename(a), os.path.basename(b), n, len(same), len(keys), len(missing)))
    bad = [k for k in keys if k not in same]
    if bad:
        print('  differing: %s' % ', '.join(bad[:12]))
    print('RESULT: %s' % ('EQUAL' if not bad else 'DIFFER'))
    return 0 if not bad else 1


def check(n, n_id):
    use_code('HEAD')
    fails = []
    cn, c32 = load(NEW), load(LD32)
    fn, f32 = flat(cn), flat(c32)
    diff = sorted(k for k in set(fn) | set(f32) if k != '_BASE_CONFIG_' and fn.get(k, '<absent>') != f32.get(k, '<absent>'))
    print('1. resolved config keys that differ from 27937\'s: %s' % ', '.join(
        '%s %s -> %s' % (k, f32.get(k, '<absent>'), fn.get(k, '<absent>')) for k in diff))
    if set(diff) != {'DATA_CONFIG.BEAM_DISTILL.BEAM_RATIO', 'DATA_CONFIG.BEAM_DISTILL.BIN_RATIO'} or \
            (cn.DATA_CONFIG.BEAM_DISTILL.BEAM_RATIO, cn.DATA_CONFIG.BEAM_DISTILL.BIN_RATIO) != (4, 2):
        fails.append('1')
    ds = {k: dataset(load(p)) for k, p in (('new', NEW), ('ld32', LD32), ('stage2', STAGE2), ('lattice', LATTICE),
                                           ('density', DENSITY))}
    assert len({len(d.infos) for d in ds.values()}) == 1
    idx = frames(ds['new'], n)
    same_pts = same_box = 0
    for i in idx[:n_id]:
        (a,), (s, _) = sample(ds['new'], i, 1000 + i), sample(ds['stage2'], i, 1000 + i)
        same_pts += np.array_equal(as_set(a['points']), as_set(s['points']))
        b = np.asarray(s['gt_boxes'])
        keep = (b[:, 7] <= 0) | (count_in(s['points'], b) >= 1) if len(b) else np.zeros(0, dtype=bool)
        same_box += np.array_equal(np.asarray(a['gt_boxes']), b[keep])
    k = len(idx[:n_id])
    print('2. identity over %d frames: new == stage-2 student points %d/%d; gt_boxes == its recounted boxes %d/%d'
          % (k, same_pts, k, same_box, k))
    if not (same_pts == same_box == k):
        fails.append('2')
    pts = {name: [] for name in ds}
    cars = dropped = left_empty = 0
    t0 = time.time()
    for i in idx:
        for name in ('new', 'ld32', 'lattice', 'density'):
            d = sample(ds[name], i, 2000 + i)[0]
            pts[name].append(len(d['points']))
            if name == 'new':
                b = np.asarray(d['gt_boxes'])
                c = b[b[:, 7] == 1] if len(b) else b
                left_empty += int((count_in(d['points'], c) == 0).sum()) if len(c) else 0
        s, _ = sample(ds['stage2'], i, 2000 + i)
        b = np.asarray(s['gt_boxes'])
        c = b[b[:, 7] == 1] if len(b) else b
        if len(c):
            cars += len(c)
            dropped += int((count_in(s['points'], c) == 0).sum())
    dt = (time.time() - t0) / len(idx) / 5
    m = {k2: np.mean(v) for k2, v in pts.items() if v}
    print('3. points per sample after the processor (%d frames): new 16* %.0f, 27937 32-row %.0f, lattice 27807 %.0f, '
          'density 27850 %.0f; new / lattice %.3f, new / density %.3f'
          % (len(idx), m['new'], m['ld32'], m['lattice'], m['density'], m['new'] / m['lattice'],
             m['new'] / m['density']))
    print('4. Car training boxes the recount drops (0 points of the 16* cloud): %d/%d = %.3f; left with 0 points: %d'
          % (dropped, cars, dropped / max(cars, 1), left_empty))
    if left_empty:
        fails.append('4')
    print('5. loader seconds per sample: %.3f' % dt)
    print('RESULT: %s' % ('ALL PASS' if not fails else 'FAIL ' + ', '.join(fails)))
    return 1 if fails else 0


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'dump':
        sys.exit(dump(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]))
    if mode == 'compare':
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    sys.exit(check(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 40))
