"""Item 186 (experiments_md 20261003_05 §5): how much better could the pseudo-label teacher get if it read the target accumulated and thinned (N->W)?

ANALYSIS ONLY: Waymo labels move the points of arm G, so G is the upper limit of any compensation by pseudo-label boxes, never a method. Evaluation only.
Pseudo-labels are made before training, so the clouds may lie before and after the labelled one: 7 clouds, 1.5 s back to 1.5 s ahead in steps of 0.5 s.

    S   the recorded cloud
    E   7 clouds by ego motion alone, thinned at random to the density of the teacher's own training clouds (user): in every 1.5 m range bin the points
        of S times q, q = mean points of the accumulated nuScenes clouds (22 / 17 sweeps) over those of a Waymo cloud, both from TRAIN clouds, no label
    G   as E, and the points in every labelled box moved onto that object's box in the labelled cloud. The deciding arm
    F   as G, with q not below 1: beyond 35 m, where the training clouds are sparser than Waymo's, no point is lost against S

E, G and F are shuffled and the voxel cap is the teacher's 150,000, so that what goes over it falls out at random, as in its training.

    python analysis/item186_teacher_input_bound.py check --out DIR      (CPU, a few frames)
    python analysis/item186_teacher_input_bound.py run --out DIR [--stride 4]      saves every 50 batches and goes on from there
    python analysis/item186_teacher_input_bound.py read --out DIR
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

from analysis.item184_component_swap import load_part, save_part  # noqa: E402
from analysis.item185_target_resampled import BIN, MOVING, PAIRS, dataset, inside, truth  # noqa: E402

OFFSETS = (0, -5, 5, -10, 10, -15, 15)      # frames of 0.1 s; the labelled cloud first
ARMS = 'SEGF'
HIST = '/home/koyama/data/depth_sensitivity_20261017/'      # 20261017_10: points per 5 m of the voxel input, 0-75 m
FRAMES = {'n008': 22, 'n015': 17}
CAP = 150000
DET = {s: PAIRS['n2w']['det']['ACC', s] for s in (666, 667)}
SEED = 186


def density_ratio(weights=(15695 / 28130, 12435 / 28130), path=HIST):
    """q per 1.5 m bin: linear between the centres of the 5 m bins, constant beyond the first and the last."""
    d, w = [pickle.load(open(path + f, 'rb')) for f in ('nuscenes.pkl', 'targets.pkl')]
    src = sum(k * np.mean([a[0]['waymo'][n]['V1a'] for a in d[v]], 0) for k, (v, n) in zip(weights, FRAMES.items())); q = src / np.mean([a['V1a'] for a in w['waymo']], 0)
    return np.interp((np.arange(72) + 0.5) * BIN, (np.arange(15) + 0.5) * 5.0, q)


def thin_to_rate(one, acc, q, shift, pcr, rng):
    """`acc` (first block `one`) inside the grid, thinned at random, every point alike, to q times `one`'s number of points per range bin; all where it has fewer."""
    assert len(acc) >= len(one) and np.array_equal(acc[:len(one), :3], one[:, :3]); one, acc = one[inside(one, shift, pcr)], acc[inside(acc, shift, pcr)]
    b1, bn = [np.minimum((np.hypot(p[:, 0] + shift[0], p[:, 1] + shift[1]) / BIN).astype(int), len(q) - 1) for p in (one, acc)]
    need = np.round(np.bincount(b1, minlength=len(q)) * q).astype(int); order = np.lexsort((rng.random(len(acc)), bn))
    start = np.concatenate([[0], np.cumsum(np.bincount(bn, minlength=len(q)))[:-1]]); return acc[np.sort(order[np.arange(len(acc)) - start[bn[order]] < need[bn[order]]])]


def frame_indices(x):
    """load_data_to_gpu has moved the batch's frame indices to the GPU as floats: bring them back before numpy reads them."""
    x = x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x); out = np.atleast_1d(x).round().astype(np.int64); assert np.array_equal(out, np.atleast_1d(x)); return out.tolist()


def count_voxels(p, low, size):
    """Occupied voxels of an N x 3 tensor. No integer matrix product: CUDA has none."""
    v = ((p - low) / size).floor().long(); return (v[:, 0] + 4096 * v[:, 1] + 4096 * 4096 * v[:, 2]).unique().numel()


class Clouds:
    """One item = the four arms of one frame, built from the same 7 clouds, each through the dataset's own processing."""

    def __init__(self, ds, idx, q):
        self.ds, self.idx, self.q = ds, list(idx), q; c = ds.dataset_cfg; self.shift, self.pcr = list(c.SHIFT_COOR), list(c.POINT_CLOUD_RANGE)
        self.cloud = None; ds.get_lidar_with_sweeps = lambda info: self.cloud.copy()

    def __len__(self):
        return len(self.idx)

    def used(self, info):
        pc = info['point_cloud']; f = self.ds._frame_index
        return [self.ds._sweep_infos[f[pc['lidar_sequence'], pc['sample_idx'] + o]] for o in OFFSETS if (pc['lidar_sequence'], pc['sample_idx'] + o) in f]

    def build(self, info):
        """arm -> points in the labelled cloud's vehicle frame, before SHIFT_COOR."""
        from pcdet.datasets.motion_compensation import move_points_between_boxes
        S_now = np.linalg.inv(np.asarray(info['pose'])); now = self.ds._tracked_boxes(info, S_now); ego, moved = [], []
        for o in self.used(info):
            pc = o['point_cloud']; p = self.ds.get_lidar(pc['lidar_sequence'], pc['sample_idx'], o.get('num_points_of_each_lidar', None)); first = not ego
            if not first:
                T = S_now @ np.asarray(o['pose']); p[:, :3] = p[:, :3] @ T[:3, :3].T + T[:3, 3]
            ego.append(p); moved.append(p if first else move_points_between_boxes(p, self.ds._tracked_boxes(o, S_now), now))
        def thin(acc, q):
            rng = np.random.default_rng([SEED, info['point_cloud']['sample_idx'], len(ego[0])]); return rng.permutation(thin_to_rate(ego[0], np.concatenate(acc), q, self.shift, self.pcr, rng))

        return {'S': ego[0], 'E': thin(ego, self.q), 'G': thin(moved, self.q), 'F': thin(moved, np.maximum(self.q, 1.0))}

    def __getitem__(self, i):
        out = []; clouds = self.build(self.ds.infos[self.idx[i]])
        for a in ARMS:
            self.cloud = clouds[a]; d = self.ds[self.idx[i]]; d['item179_index'] = self.idx[i]; out.append(d)
        return out

    def collate(self, items):
        return [self.ds.collate_batch(list(x)) for x in zip(*items)]


def frame_truth(c, i):
    """truth() of item 185 with the sensor's largest displacement among the clouds used."""
    info = c.ds.infos[i]; f, box, speed, _ = truth(c.ds, 'n2w', i, 2); at = np.asarray(info['pose'])[:2, 3]
    return f, box, speed, max(float(np.linalg.norm(np.asarray(o['pose'])[:2, 3] - at)) for o in c.used(info))


def make(logger, idx=None, stride=4, limit=None):
    ds = dataset('n2w', 2, logger, cap=CAP); return Clouds(ds, list(range(0, len(ds), stride))[:limit] if idx is None else idx, density_ratio())      # 2 sweeps: the set keeps its index of all frames


def check(a):
    from pcdet.utils import common_utils
    c = make(common_utils.create_logger(None, rank=0)); keep = {}; print('q at 5, 10, .. 70 m:', np.round(c.q[(np.arange(5, 75, 5) / BIN).astype(int)], 2))
    for i in list(range(700, len(c.ds), len(c.ds) // 10))[:10]:
        info = c.ds.infos[i]; v = c.build(info); f, box, speed, ego = frame_truth(c, i); n = {k: v[k][inside(v[k], c.shift, c.pcr)] for k in ARMS}
        vox = [len(np.unique(np.floor((p[:, :3] + c.shift - np.array(c.pcr[:3])) / [0.1, 0.1, 0.15]).astype(np.int64) @ [1, 2000, 4000000])) for p in n.values()]
        print('%s  %d clouds, points %s, voxels %s, sensor moved %.1f m, cars %d (moving %d)' % (f[-30:], len(c.used(info)), [len(p) for p in n.values()], vox, ego, len(box), (speed > MOVING).sum()), flush=True)
        keep[f] = dict({k: p[:, :3] for k, p in v.items()}, box=box, speed=speed, ego=ego)
    a.out.mkdir(parents=True, exist_ok=True); pickle.dump(keep, open(a.out / 'clouds.pkl', 'wb'))


def run(a):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from torch.utils.data import DataLoader
    from analysis.item179_activations import in_boxes, load_cfg
    a.out.mkdir(parents=True, exist_ok=True); logger, t0 = common_utils.create_logger(None, rank=0), time.time(); cfg = load_cfg(PAIRS['n2w']['cfg']); c = make(logger, stride=a.stride, limit=a.limit)
    part, same = a.out / 'run.part.pkl', dict(stride=a.stride, batch=a.batch, limit=a.limit, offsets=OFFSETS, q=[round(float(x), 6) for x in c.q]); st = load_part(part, **same) or dict(same=same, k=0, rec={(s, x): {} for s in DET for x in ARMS}, gt={}, cars=[], vox=[])
    models = {}; total = len(c); c.idx = c.idx[st['k'] * a.batch:]; logger.info('[item186] starts at batch %d' % st['k'])
    for s, (ckpt, _) in DET.items():
        m = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=c.ds); m.load_params_from_file(filename=ckpt, logger=logger, to_cpu=False); models[s] = m.cuda().eval()
    shift = torch.tensor(c.shift, dtype=torch.float32).cuda(); low, size = torch.tensor(c.pcr[:3]).cuda().float(), torch.tensor([0.1, 0.1, 0.15]).cuda()

    def grid(d, b):
        p = d['points'][d['points'][:, 0] == b][:, 1:4]; return p[(p[:, 2] >= c.pcr[2]) & (p[:, 2] < c.pcr[5])]
    with torch.no_grad():
        for k, arms in enumerate(DataLoader(c, batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=c.collate), st['k']):
            for d in arms:
                load_data_to_gpu(d); assert list(d['frame_id']) == list(arms[0]['frame_id'])
            for b, i in enumerate(frame_indices(arms[0]['item179_index'])):
                f, box, speed, ego = frame_truth(c, i); assert f == arms[0]['frame_id'][b]; st['gt'][f] = (box, speed, ego); g = torch.tensor(box).cuda(); g[:, :3] += shift; cols = [g[:, :2].norm(dim=1)]
                every = [count_voxels(grid(d, b), low, size) for d in arms]; fed = [d['voxel_coords'][:, 0].eq(b).sum().item() for d in arms]
                assert all(abs(min(e, CAP) - v) <= 0.002 * v for e, v in zip(every, fed)), (every, fed); st['vox'].append(every)
                for d in arms:
                    p = grid(d, b); m = in_boxes(p, g, 0.0, 0.0); hit = torch.zeros(len(g), 122, device=p.device)
                    hit.index_add_(1, torch.floor((p[:, 2] + 2) / 0.05).long().clamp(0, 121), m.float()); cols += [m.sum(1).float(), (hit > 0).sum(1).float()]
                st['cars'].append(torch.stack(cols, 1).cpu().numpy())
            for s, m in models.items():
                for x, d in zip(ARMS, arms):
                    for q in c.ds.generate_prediction_dicts(d, m(dict(d))[0], cfg.CLASS_NAMES):
                        w = q['name'] == 'Car'; st['rec'][s, x][q['frame_id']] = (q['boxes_lidar'][w].astype(np.float32), q['score'][w].astype(np.float32))
            if k == 9:
                for s in DET:
                    logger.info('[item186] seed %d: S gives the stored detections on %d frames, largest score difference %.4f' % (s, len(st['gt']), same_detections(st['rec'][s, 'S'], saved(s, set(st['gt'])))))
            if k % 50 == 49:
                st['k'] = k + 1; save_part(part, st); logger.info('[item186] %d/%d frames, %.0f min' % (len(st['gt']), total, (time.time() - t0) / 60))
    pickle.dump(st, open(a.out / 'run.pkl', 'wb')); part.unlink(missing_ok=True); logger.info('[item186] done, %d frames, %.0f min' % (len(st['gt']), (time.time() - t0) / 60))


def saved(s, keep):
    _, p = DET[s]; return {r['frame_id']: (r['boxes_lidar'][r['name'] == 'Car'].astype(np.float32), r['score'][r['name'] == 'Car']) for r in pickle.load(open(TOOLS.parent / 'output' / p, 'rb')) if r['frame_id'] in keep}


def same_detections(new, old, tol=0.01):
    """Largest difference of the sorted scores above 0.1; raises when arm S does not give the stored detections."""
    worst = 0.0
    for f, (_, q) in new.items():
        a, b = [np.sort(x[x > 0.1])[::-1] for x in (q, old[f][1])]; n = min(len(a), len(b)); rest = np.concatenate([a[n:], b[n:]])
        worst = max([worst, float(np.abs(a[:n] - b[:n]).max(initial=0)), float(rest.max(initial=0.1) - 0.1)])
    assert worst < tol, 'arm S differs from the stored detections: score difference %.3f' % worst
    return worst


def read(a):
    import item182_waymo_gap_by_car as I
    import waymo_target_residual as W
    d = pickle.load(open(a.out / 'run.pkl', 'rb')); gt, rec = d['gt'], dict(d['rec']); fids = list(gt); keep = set(fids); cars, vox = np.concatenate(d['cars']), np.array(d['vox'])
    for s in DET:
        rec[s, 'saved'] = saved(s, keep)
    r, speed = [np.concatenate(x) for x in ([np.hypot(gt[f][0][:, 0], gt[f][0][:, 1]) for f in fids], [gt[f][1] for f in fids])]; ego = np.concatenate([[gt[f][2]] * len(gt[f][0]) for f in fids]); n = len(r)
    G = {'all': r >= 0, '0-20 m': r < 20, '20-35 m': (r >= 20) & (r < 35), '35-50 m': (r >= 35) & (r < 50), '50+ m': r >= 50, 'standing': speed <= MOVING, 'moving': speed > MOVING, 'speed unknown': np.isnan(speed),
         'sensor < 1 m': ego < 1, 'sensor 1-5 m': (ego >= 1) & (ego < 5), 'sensor >= 5 m': ego >= 5}
    print('%d frames, %d cars; voxels S / E / G / F %s, frames over 150,000 %s %%; the sensor moves %.1f m (median)\npoints / distinct 5 cm heights per car with 5 or more points in S:' % (len(fids), n, vox.mean(0).round(), (100 * (vox > CAP).mean(0)).round(1), np.median([gt[f][2] for f in fids])))
    for g, m in G.items():
        q = cars[m & (cars[:, 1] >= 5)]; print('  %-14s cars %6d  S %.1f / %.2f  E %.1f / %.2f  G %.1f / %.2f  F %.1f / %.2f' % ((g, m.sum()) + tuple(q[:, 1:].mean(0))))
    off = np.concatenate([[0], np.cumsum([len(gt[f][0]) for f in fids])])
    for thr in (0.7, 0.5):
        ap, cred = {}, {}
        for key, v in rec.items():
            sc, tp, own = [], [], []
            for j, f in enumerate(fids):
                m = W.greedy_match(gt[f][0], v[f][0], v[f][1], thr)[0]; sc.append(v[f][1]); tp.append(m >= 0); own.append(np.where(m >= 0, m + off[j], -1))
            sc, tp, own = [np.concatenate(x) for x in (sc, tp, own)]; ap[key] = I.ap_r40(sc, tp, n); e = np.zeros(n); e[own[tp]] = I.interpolated_credit(sc, tp, n)[tp]; cred[key] = 100 * e / n
        print('\n# teacher ACC, Car BEV AP at IoU %.1f\n| seed | saved | S | E | G | F | E - S | G - S | F - S |\n|---|---|---|---|---|---|---|---|---|' % thr)
        for s in DET:
            print('| %d | %.2f | %.2f | %.2f | %.2f | %.2f | %+.2f | %+.2f | %+.2f |' % (s, *[ap[s, x] for x in ('saved',) + tuple(ARMS)], *[ap[s, x] - ap[s, 'S'] for x in 'EGF']))
        print('\nby car, contributions in AP, seeds 666 / 667\n| cars | S | E - S | G - S | F - S |\n|---|---|---|---|---|')
        for g, m in G.items():
            print('| %s | %s |' % (g, ' | '.join(' / '.join('%.2f' % (cred[s, x][m].sum() - (cred[s, 'S'][m].sum() if x != 'S' else 0)) for s in DET) for x in ARMS)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['check', 'run', 'read']); p.add_argument('--out', type=Path, default=Path('/storage/item186')); p.add_argument('--stride', type=int, default=4)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=11); p.add_argument('--limit', type=int, default=None); a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis'))
    {'check': check, 'run': run, 'read': read}[a.mode](a)
