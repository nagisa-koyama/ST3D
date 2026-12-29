"""Item 173 (experiments_md T05 §5) checks before its GPU jobs. ANALYSIS; no target label is read.

identity: on N frames per block, with the same random draws,
  - row 1a (DTS's released start with nuScenes intensity / 255) serves the released start's sample with the intensity column divided and
    every other number equal (augmentation, up-sampling and voxel limit live);
  - row 2 (our accumulation in the recipe) serves, on nuScenes' two platforms, the clouds of item 105's method with the intensity column
    added in 0-1, and its Car boxes, when both are given the recipe's height shift and no augmentation;
  - row 2's augmented samples hold Car alone, at most 150,000 voxels of at most 5 points, and at least one frame over 80,000 voxels (the
    release's limit would cut it).
bench: samples per second of row 2's two loaders at <workers> processes each, batches of 8, as one GPU's rank reads them, and the
  resident memory of the processes.

    python analysis/item173_checks.py identity 40
    python analysis/item173_checks.py bench <workers> <batches per loader>
"""
import copy
import os
import sys
import time

import numpy as np

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TOOLS)
import _init_path  # noqa: E402,F401

D = 'cfgs/da-ieee-access/item173/centerpoint-car-dtsrecipe-'
A2_START = 'cfgs/da-ieee-access/item132/centerpoint-car-official-dts-start-nuscenes2kitti.yaml'
OURS = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-nuscenes2kitti.yaml'


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    return cfg_from_yaml_file(path, EasyDict())


def build(block, classes, workers=0, batch=8):
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    ds, dl, _ = build_dataloader(dataset_cfg=copy.deepcopy(block), class_names=classes, batch_size=batch, dist=False, workers=workers,
                                 logger=common_utils.create_logger(), training=True, model_ontology='kitti')
    return ds, dl


def draw(ds, i):
    np.random.seed(1000 + int(i))
    return ds[int(i)]


def identity(n):
    fails = []
    new, ref = load(D + 'dts-start-int255-nuscenes2kitti.yaml'), load(A2_START)
    a, b = build(new.DATA_CONFIG, new.CLASS_NAMES)[0], build(ref.DATA_CONFIG, ref.CLASS_NAMES)[0]
    ok = up = 0
    hi = 0.0
    for i in np.linspace(0, len(a) - 1, n).astype(int):
        x, y = draw(a, i), draw(b, i)
        same = x['frame_id'] == y['frame_id'] and np.array_equal(x['gt_boxes'], y['gt_boxes']) \
            and np.array_equal(x['voxel_coords'], y['voxel_coords']) and np.array_equal(x['voxel_num_points'], y['voxel_num_points']) \
            and np.array_equal(x['voxels'][..., :3], y['voxels'][..., :3]) \
            and np.allclose(x['voxels'][..., 3] * 255.0, y['voxels'][..., 3], atol=1e-3)
        ok += same
        hi = max(hi, float(x['voxels'][..., 3].max()))
        up += float(y['voxels'][..., 3].max()) > 1.0
    print('row 1a: %d of %d samples equal the released start\'s but for the division; largest intensity %.3f; released > 1 on %d' % (ok, n, hi, up))
    if ok != n or hi > 1.0 or up < n:
        fails.append('row 1a')

    start, ours = load(D + 'accum-start-nuscenes2kitti.yaml'), load(OURS)
    for key in ('NUSCENES_N008', 'NUSCENES_N015'):
        s, o = copy.deepcopy(start.DATA_CONFIGS[key]), copy.deepcopy(ours.DATA_CONFIGS[key])
        for blk in (s, o):
            blk.DATA_AUGMENTOR.DISABLE_AUG_LIST = [e.NAME for e in blk.DATA_AUGMENTOR.AUG_CONFIG_LIST]
            blk.SHIFT_COOR = list(s.SHIFT_COOR)
        a, b = build(s, start.CLASS_NAMES)[0], build(o, ours.CLASS_NAMES)[0]
        ok = seen = 0
        for i in np.linspace(0, len(a) - 1, 3 * n).astype(int):
            if seen == n:
                break
            x = draw(a, i)
            y = draw(b, i)
            if x['frame_id'] != y['frame_id']:      # a frame without a box of the classes is drawn again; not the same frame, not compared
                continue
            seen += 1
            car = y['gt_boxes'][y['gt_boxes'][:, 7] == 1]
            ok += np.array_equal(x['points'][:, :3], y['points'][:, :3]) and np.array_equal(x['gt_boxes'], car) \
                and x['points'].shape[1] == 4 and 0.0 <= x['points'][:, 3].min() and x['points'][:, 3].max() <= 1.0
        print('row 2 %s: %d of %d clouds and Car box sets equal the method\'s, intensity in 0-1' % (key, ok, seen))
        if ok != seen or seen < n:
            fails.append('row 2 ' + key)
        ds = build(start.DATA_CONFIGS[key], start.CLASS_NAMES)[0]
        vox, pts, lab, over = [], [], set(), 0
        for i in np.linspace(0, len(ds) - 1, n).astype(int):
            d = draw(ds, i)
            vox.append(d['voxels'].shape[0])
            pts.append(d['voxels'].shape[1])
            lab |= set(d['gt_boxes'][:, 7].tolist())
        over = int((np.array(vox) > 80000).sum())
        print('row 2 %s augmented: voxels median %d max %d, frames over 80,000: %d of %d, points per voxel %d, labels %s' % (
            key, np.median(vox), max(vox), over, n, max(pts), sorted(lab)))
        if max(vox) > 150000 or max(pts) != 5 or lab != {1.0} or not over:
            fails.append('row 2 augmented ' + key)
    print('CHECKS ' + ('PASS' if not fails else 'FAIL: ' + '; '.join(fails)))
    return 1 if fails else 0


def rss_gb():
    me, tot = os.getpid(), 0.0
    kids = {me}
    for _ in range(3):
        for p in filter(str.isdigit, os.listdir('/proc')):
            try:
                if int(open('/proc/%s/stat' % p).read().rsplit(')', 1)[1].split()[1]) in kids:
                    kids.add(int(p))
            except (OSError, IndexError):
                pass
    for p in kids:
        try:
            tot += [int(ln.split()[1]) for ln in open('/proc/%d/smaps_rollup' % p) if ln.startswith('Pss:')][0] / 1e6
        except (OSError, IndexError):
            pass
    return tot, len(kids)


def bench(workers, batches):
    c = load(D + 'accum-start-nuscenes2kitti.yaml')
    its = [iter(build(c.DATA_CONFIGS[k], c.CLASS_NAMES, workers)[1]) for k in c.DATA_CONFIGS]
    for it in its:
        next(it)
    for _ in range(2 * workers):                    # empty what the start-up prefetched
        for it in its:
            next(it)
    t0 = time.perf_counter()
    for _ in range(batches):
        for it in its:
            next(it)
    dt = time.perf_counter() - t0
    mem, procs = rss_gb()
    print('BENCH workers %d per loader x %d loaders, threads %s, cpus %d: %.2f samples/s, %.1f GB in %d processes (forked)' % (
        workers, len(its), os.environ.get('OMP_NUM_THREADS', 'unset'), len(os.sched_getaffinity(0)), batches * len(its) * 8 / dt, mem, procs))
    return 0


if __name__ == '__main__':
    sys.exit(identity(int(sys.argv[2])) if sys.argv[1] == 'identity' else bench(int(sys.argv[2]), int(sys.argv[3])))
