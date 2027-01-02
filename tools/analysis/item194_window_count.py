"""What a window of CenterPoint's sparse 3D backbone holds on a car: lines at the grid, lines drawn at random, points drawn at random (experiments_md 20261003_05 §5
item 194; the user's question of 2027-01-02: at 30 m a cell holds one line or none, and random points fill as many voxels; is it the filled rows?). CPU, Waymo and nuScenes
TRAIN, labels used for the count only.

    python analysis/item194_window_count.py <frames> <draws> <out.json>

Arms on the same Waymo TOP clouds and the same cars: P lines nearest the 1.33 deg grid, R the same number of lines at random (ROW_DRAW), L points at random, as many as P in every
5 m range bin of the frame; N = nuScenes' own clouds and cars. Per car and backbone stage (cells of 1, 2, 4, 8 voxels): filled cells, filled z layers, filled (x, y) columns, and
over the 3x3x3 windows centred on a filled cell of the car: filled cells beside the centre in its own layer / in the other two layers, lines, share with more than one line.
Windows see the whole cloud, as the convolution does.

For IA-SSD (item 194d), the same arms and cars: over the balls of its first two grouping layers (0.2, 0.8 and 1.6 m in radius) centred on each point of the car, the other
points on the centre's own line, those on other lines, and the lines. Every point is a centre here; IA-SSD takes a sample of them.
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from item194_random_rows_check import LATTICE, arm_masks, load_cfg  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets.waymo import waymo_rings as W  # noqa: E402
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

BANDS = [(10, 20), (20, 30), (30, 40), (40, 50)]
VOX = np.array([0.1, 0.1, 0.15])
RADII = (0.2, 0.8, 1.6)
KEYS = ('points', 'lines', 'cells', 'layers', 'columns', 'same', 'other', 'win_lines', 'multi')


def car_stats(xyz, line, inside, lo, stride):
    """Statistics of one car at one stage. `inside`: the car's points; the windows use every point of `xyz` near it."""
    cell = np.floor((xyz - lo) / (VOX * stride)).astype(np.int64)
    c = np.unique(cell[inside], axis=0)
    near = np.all((cell >= c.min(0) - 1) & (cell <= c.max(0) + 1), axis=1)
    pc, pl = cell[near], line[near]
    filled = np.unique(pc, axis=0)
    d = filled[None] - c[:, None]                                     # centres x filled cells
    hit = np.abs(d).max(2) <= 1
    same, other = (hit & (d[:, :, 2] == 0)).sum(1) - 1, (hit & (d[:, :, 2] != 0)).sum(1)
    win = np.abs(pc[None] - c[:, None]).max(2) <= 1                    # centres x points
    ids = np.unique(pl)
    n_lines = sum((win[:, pl == k].any(1)).astype(int) for k in ids)
    return (int(inside.sum()), len(np.unique(line[inside])), len(c), len(np.unique(c[:, 2])), len(np.unique(c[:, :2], axis=0)), float(same.mean()),
            float(other.mean()), float(n_lines.mean()), float((n_lines > 1).mean()))


def ball_stats(xyz, line, inside):
    """Per radius: mean over the car's points of (other points of the same line, points of other lines, lines) within the ball."""
    c, cl = xyz[inside], line[inside]
    near = np.all((xyz >= c.min(0) - RADII[-1]) & (xyz <= c.max(0) + RADII[-1]), axis=1)
    p, pl = xyz[near], line[near]
    d2, eq, ids, res = ((c[:, None] - p[None]) ** 2).sum(2), cl[:, None] == pl[None], np.unique(pl), []
    for r in RADII:
        hit = d2 <= r * r
        res += [float((hit & eq).sum(1).mean() - 1), float((hit & ~eq).sum(1).mean()), float(sum(hit[:, pl == k].any(1).astype(int) for k in ids).mean())]
    return res


def add(out, arm, xyz, line, boxes, inside, lo):
    for k, b in enumerate(boxes):
        r = float(np.hypot(b[0], b[1]))
        band = next((i for i, (x, y) in enumerate(BANDS) if x <= r < y), None)
        if band is None:
            continue
        out.setdefault((arm, band), dict(n=0, empty=0, v=[]))
        o = out[(arm, band)]
        o['n'] += 1
        if not inside[k].any():
            o['empty'] += 1
            continue
        o['v'].append([car_stats(xyz, line, inside[k], lo, s) for s in (1, 2, 4, 8)])
        o.setdefault('b', []).append(ball_stats(xyz, line, inside[k]))


def in_boxes(xyz, boxes):
    return roiaware_pool3d_utils.points_in_boxes_cpu(xyz.astype(np.float32), boxes.astype(np.float32)) > 0


def main(n, draws, path):
    c, log, rng, out = load_cfg(LATTICE), common_utils.create_logger(), np.random.default_rng(1942), {}
    mk = lambda d: build_dataloader(dataset_cfg=d, class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0, logger=log, training=True, model_ontology=c.get('ONTOLOGY'))[0]  # noqa: E731
    ds, rp = mk(c.DATA_CONFIG), c.DATA_CONFIG.RING_PATTERN
    calib, lo = pickle.load(open(rp.TOP_CALIB, 'rb')), np.asarray(ds.point_cloud_range[:3], float) - np.asarray(c.DATA_CONFIG.get('SHIFT_COOR', [0, 0, 0]), float)
    for i in np.linspace(0, len(ds.infos) - 1, n).astype(int):
        info = ds.infos[i]
        seq, raw, cnt = info['point_cloud']['lidar_sequence'], ds._raw_frame(info), np.asarray(info['num_points_of_each_lidar']).astype(int)
        top = raw[:cnt[0]]
        beam, col, _, inc, _ = W.top_beam_ids(top[:, :3], calib[seq]['extrinsic'], calib[seq]['inclinations'])
        ok, xyz = top[:, 5] == -1, top[:, :3].astype(float)
        boxes = np.asarray(info['annos']['gt_boxes_lidar'])[np.asarray(info['annos']['name']) == 'Vehicle'][:, :7]
        if not len(boxes):
            continue
        inside = in_boxes(xyz, boxes) & ok
        seen = inside.sum(1) > 0
        boxes, inside, rbin = boxes[seen], inside[seen], (np.hypot(xyz[:, 0], xyz[:, 1]) // 5).astype(int)
        for _ in range(draws):
            masks = {k: m & ok for k, (m, _) in arm_masks(beam, col, inc, rp, rng).items()}
            L = np.zeros(len(xyz), bool)
            for b in np.unique(rbin):
                pool = np.flatnonzero(ok & (rbin == b))
                L[rng.choice(pool, int((masks['lattice'] & (rbin == b)).sum()), replace=False)] = True
            for arm, m in (('P', masks['lattice']), ('R', masks['random']), ('L', L)):
                add(out, arm, xyz[m], beam[m], boxes, inside[:, m], lo)
    nu, sh = mk(c.DATA_CONFIG_TAR), np.asarray(c.DATA_CONFIG_TAR.get('SHIFT_COOR', [0, 0, 0]), float)
    lo = np.asarray(nu.point_cloud_range[:3], float) - sh
    for i in np.linspace(0, len(nu.infos) - 1, n * 2).astype(int):
        info = nu.infos[i]
        p = np.fromfile(str(nu.root_path / info['lidar_path']), np.float32).reshape(-1, 5)
        p = p[~((np.abs(p[:, 0]) < 1.5) & (np.abs(p[:, 1]) < 1.5))]
        boxes = np.asarray(info['gt_boxes'])[np.asarray(info['gt_names']) == 'car'][:, :7]
        if len(boxes):
            inside = in_boxes(p[:, :3], boxes)
            seen = inside.sum(1) > 0
            add(out, 'N', p[:, :3].astype(float), p[:, 4].astype(int), boxes[seen], inside[seen], lo)
    res = {}
    for s in range(4):
        print('\nstage %d, window %.1f x %.1f x %.2f m (mean over cars with a point)' % (s + 1, *(3 * VOX * 2 ** s)))
        print('range arm   cars empty | ' + ' '.join('%9s' % k for k in KEYS))
        for b, (x, y) in enumerate(BANDS):
            for arm in 'PRLN':
                o = out[(arm, b)]
                m = np.array(o['v'])[:, s].mean(0)
                res['%s_%d-%d_s%d' % (arm, x, y, s + 1)] = dict(zip(KEYS, m.tolist()), n=o['n'], empty=o['empty'] / o['n'])
                print('%d-%d   %s  %5d %.3f | ' % (x, y, arm, o['n'], o['empty'] / o['n']) + ' '.join('%9.2f' % v for v in m))
    print('\nIA-SSD: per ball radius, other points on the centre\'s line | points on other lines | lines')
    for b, (x, y) in enumerate(BANDS):
        for arm in 'PRLN':
            m = np.array(out[(arm, b)]['b']).mean(0)
            res['%s_%d-%d_balls' % (arm, x, y)] = m.tolist()
            print('%d-%d   %s  ' % (x, y, arm) + '   '.join('%.1f m: %6.2f %6.2f %5.2f' % ((q,) + tuple(m[3 * i:3 * i + 3])) for i, q in enumerate(RADII)))
    json.dump(res, open(path, 'w'), indent=1)
    print('WINDOW COUNT DONE')


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
