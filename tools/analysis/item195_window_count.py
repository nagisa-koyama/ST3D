"""What a window of CenterPoint's sparse 3D backbone holds on a car of accumulation's training clouds and of the target (experiments_md episodes/20270102_01): item 194's count
(item194_window_count.py) for the other direction. CPU, nuScenes and Waymo TRAIN, labels used for the count only; a count, no AP.

    python analysis/item195_window_count.py <frames per platform> <out.json>

nuScenes cars that hold a point in the present frame, both platforms: S the present frame, X accumulated on scanned surfaces and thinned, EQ accumulated and thinned (X, EQ: the rows' own
keep probability per 1.5-m bin, /home/koyama/data/item195/boxes_*.json, /home/koyama/data/item143/eq/v2/boxes_*.json), ACC accumulated. W = Waymo's cars, every LiDAR.
Per car and backbone stage (cells of 1, 2, 4, 8 voxels): points, filled cells, filled z layers, filled (x, y) columns, filled cells beside a filled cell in its own layer / in the two
layers above and below.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from analysis.item143_eq_checks import build, load_cfg, strided  # noqa: E402
from analysis.item194_window_count import BANDS, VOX, in_boxes  # noqa: E402
from analysis.item195_scanned_checks import EQ, X  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

RATES = {'X': '/home/koyama/data/item195/boxes_%s.json', 'EQ': '/home/koyama/data/item143/eq/v2/boxes_%s.json'}
KEYS = ('points', 'cells', 'layers', 'columns', 'same', 'other')
ARMS = ('S', 'X', 'EQ', 'ACC', 'W')


def car_cells(xyz, inside, lo, stride):
    cell = np.floor((xyz - lo) / (VOX * stride)).astype(np.int64); c = np.unique(cell[inside], axis=0)
    f = np.unique(cell[np.all((cell >= c.min(0) - 1) & (cell <= c.max(0) + 1), axis=1)], axis=0); same = other = 0
    for i in range(0, len(c), 256):
        d = f[None] - c[i:i + 256, None]; hit = np.abs(d).max(2) <= 1; z = d[:, :, 2] == 0; same += (hit & z).sum() - len(d); other += (hit & ~z).sum()
    return int(inside.sum()), len(c), len(np.unique(c[:, 2])), len(np.unique(c[:, :2], axis=0)), same / len(c), other / len(c)


def add(out, arm, xyz, boxes, inside, lo):
    for k, b in enumerate(boxes):
        band = next((i for i, (x, y) in enumerate(BANDS) if x <= np.hypot(b[0], b[1]) < y), None)
        if band is not None:
            o = out.setdefault((arm, band), dict(n=0, v=[])); o['n'] += 1
            if inside[k].any():
                o['v'].append([car_cells(xyz, inside[k], lo, s) for s in (1, 2, 4, 8)])


def main(n, path):
    log, rng, out, cfg = common_utils.create_logger(), np.random.default_rng(195), {}, load_cfg(EQ)
    for block in ('NUSCENES_N008', 'NUSCENES_N015'):
        eq, x = build(cfg, block, log), build(load_cfg(X), block, log); m = eq.dataset_cfg.MAX_SWEEPS; shift = np.asarray(eq.dataset_cfg.SHIFT_COOR, float); lo = np.asarray(eq.point_cloud_range[:3], float) - shift
        rate = {k: np.asarray(json.load(open(v % block))['rate'], float) for k, v in RATES.items()}; assert all(len(r) == 50 for r in rate.values()) and not shift[:2].any()
        for i in strided(len(eq.infos), n):
            info = eq.infos[i]; boxes = np.asarray(info['gt_boxes'])[np.asarray(info['gt_names']) == 'car'][:, :7]
            if not len(boxes):
                continue
            clouds = {'ACC': eq.get_lidar_with_sweeps(i, m), 'X': x.get_lidar_with_sweeps(i, m)}; clouds['EQ'] = clouds['ACC']; clouds['S'] = clouds['ACC'][clouds['ACC'][:, 4] == 0]
            seen = in_boxes(clouds['S'][:, :3], boxes).any(1); boxes = boxes[seen]
            for arm, p in clouds.items():
                if arm in rate:
                    p = p[rng.random(len(p)) < rate[arm][np.minimum((np.hypot(p[:, 0], p[:, 1]) / 1.5).astype(int), 49)]]
                if len(boxes):
                    add(out, arm, p[:, :3].astype(float), boxes, in_boxes(p[:, :3], boxes), lo)
        print(block, 'done', flush=True)
    ds = build_dataloader(dataset_cfg=cfg.DATA_CONFIG_TAR, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0, logger=log, training=True, model_ontology=cfg.get('ONTOLOGY'))[0]
    lo = np.asarray(ds.point_cloud_range[:3], float) - np.asarray(cfg.DATA_CONFIG_TAR.get('SHIFT_COOR', [0, 0, 0]), float)
    for i in strided(len(ds.infos), n):
        info = ds.infos[i]; raw = ds._raw_frame(info); p = raw[raw[:, 5] == -1][:, :3].astype(float); boxes = np.asarray(info['annos']['gt_boxes_lidar'])[np.asarray(info['annos']['name']) == 'Vehicle'][:, :7]
        if len(boxes):
            inside = in_boxes(p, boxes); seen = inside.any(1); add(out, 'W', p, boxes[seen], inside[seen], lo)
    res = {}
    for s in range(4):
        print('\nstage %d, window %.1f x %.1f x %.2f m (mean over cars with a point)' % (s + 1, *(3 * VOX * 2 ** s))); print('range arm    cars empty | ' + ' '.join('%8s' % k for k in KEYS))
        for b, (lo_, hi) in enumerate(BANDS):
            for arm in ARMS:
                o = out[(arm, b)]; v = np.array(o['v'], float)[:, s].mean(0); e = 1 - len(o['v']) / o['n']; res['%s_%d-%d_s%d' % (arm, lo_, hi, s + 1)] = dict(zip(KEYS, v.tolist()), n=o['n'], empty=e)
                print('%d-%d %-4s %5d %.3f | ' % (lo_, hi, arm, o['n'], e) + ' '.join('%8.2f' % q for q in v))
    json.dump(res, open(path, 'w'), indent=1); print('WINDOW COUNT DONE')


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
