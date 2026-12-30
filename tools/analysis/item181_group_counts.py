"""Do IA-SSD's groups hold more points on Lyft-64's recorded clouds than on the clouds its scan-pattern run trained on?
(ANALYSIS, nothing is trained; experiments_md T05 item 181, the check before two trainings.)

A sum over a group can grow only if the group holds more DISTINCT points: the ball query takes at most nsample (16 / 32) of them
and repeats the first one when there are fewer. The trained max-pooling runs of item 164 (43498, 43400) read the same Lyft-64
TRAIN frames twice, in evaluation mode,
    S   thinned to nuScenes' scan pattern, their training clouds (28,672 points with copies)
    T   as recorded (110,592 points with copies)
and every group's distinct points are counted where the network forms it, so the sampled centres of all layers are the network's
own. Beside it, for the same cars, the occupied cells per 3 x 3 x 3 window of CenterPoint's sparse stages (its voxel grid).
Counts are averaged per car over the centres (cells) inside its box, then over the cars that hold some in both clouds.

    python analysis/item181_group_counts.py --out /storage/item181 [--frames 300] [--centres random]
--centres random replaces the farthest point sampling of layers 1 and 2 by a uniform draw from the DISTINCT points, seeded per
frame, and writes group_counts_random.json. Layers 3 and 6 then read scores learned under farthest point sampling, so only layer 1,
which is geometry alone, is exact there.
"""
import argparse
import json
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from analysis.item179_activations import (SeededView, distinct_points_in, frame_ids, in_boxes, load_cfg, pool)  # noqa: E402

CFG = 'cfgs/da-ieee-access-analysis/item164/iassd-x4-ringpattern-pb-lyft64.yaml'
W = '/storage/wandb/run-%s/files/ckpt/checkpoint_epoch_30.pth'
MODELS = {666: W % '20261226_115423-lyqeblyy', 667: W % '20261226_101329-uaieabm3'}
VOXEL = (0.1, 0.1, 0.15)
MARGIN = 0.1        # m, added to a box's half sizes for sampled centres (item 179)
MIN_POINTS = 5      # distinct points of a car in both clouds


def down(c, zpad=True):
    """Output cells (z, y, x) of a 3 x 3 x 3 sparse convolution of stride 2 and padding 1 (stage 4: none in z): an occupied cell
    v reaches the output cells o with |2 o - v| <= 1 (o whose window, centred on 2 o or on 2 o + 1 without padding, holds it)."""
    for ax in range(3):
        out = []
        for k in (-1, 0, 1):
            v = c[:, ax] - k - (0 if (ax > 0 or zpad) else 1)
            keep = (v % 2 == 0) & (v >= 0)
            b = c[keep].copy()
            b[:, ax] = v[keep] // 2
            out.append(b)
        c = np.unique(np.concatenate(out), axis=0)
    return c


def window_counts(c):
    """Occupied cells in the 3 x 3 x 3 window around every occupied cell, itself included."""
    m = c.max(0) + 3
    key = ((c[:, 0] + 1) * m[1] + c[:, 1] + 1) * m[2] + c[:, 2] + 1
    order = np.argsort(key)
    s, n = key[order], np.zeros(len(key), dtype=np.int64)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = key + (dz * m[1] + dy) * m[2] + dx
                i = np.minimum(np.searchsorted(s, q), len(s) - 1)
                n += s[i] == q
    return n


def random_centres(xyz, npoint, seeds):
    """(B, npoint) int32 indices: per sample a uniform draw without replacement from its distinct points (its first copies), so a
    point the budget copied is not drawn more often. With fewer distinct points than npoint the rest are repeats, as with D-FPS."""
    out = []
    for x, seed in zip(xyz, seeds):
        _, inv = torch.unique(x, dim=0, return_inverse=True)
        first = torch.full((int(inv.max()) + 1,), len(x), dtype=torch.long, device=x.device)
        first = first.scatter_reduce(0, inv, torch.arange(len(x), device=x.device), 'amin')
        g = torch.Generator().manual_seed(int(seed))
        order = torch.randperm(len(first), generator=g)
        if len(first) < npoint:
            order = torch.cat([order, torch.randint(len(first), (npoint - len(first),), generator=g)])
        out.append(first[order[:npoint].to(x.device)])
    return torch.stack(out).int()


def car_mean(pos, val, boxes, mxy, mz):
    """(per-box mean of val (K, C), number of positions (K,)) as numpy."""
    a, n = pool(val, in_boxes(pos, boxes, mxy, mz))
    return a.cpu().numpy(), n.cpu().numpy()


def build(cfg, view, logger):
    import copy
    from pcdet.datasets import __all__ as DATASETS
    b = copy.deepcopy(cfg.DATA_CONFIG if view == 'S' else cfg.DATA_CONFIG_TAR)
    b.DATA_SPLIT['test'], b.INFO_PATH['test'] = b.DATA_SPLIT['train'], b.INFO_PATH['train']
    if view == 'S':
        b.RING_PATTERN.APPLY_AT_EVAL = True
    ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=cfg.CLASS_NAMES, root_path=None, training=False, logger=logger,
                             model_ontology=cfg.get('ONTOLOGY', None))
    assert (ds.ring_pattern_cfg is not None) == (view == 'S')
    return ds


class Counter:
    """Hooks on every grouper: distinct points per group, and the module's centres."""

    def __init__(self, model):
        from pcdet.ops.pointnet2.pointnet2_batch_iassd.pointnet2_modules import first_occurrence
        self.first, self.n, self.xyz, self.names = first_occurrence, {}, {}, []
        bb = model.backbone_3d
        for k, m in enumerate(bb.SA_modules):
            if bb.layer_types[k] != 'SA_Layer' or len(m.groupers) == 0:
                continue
            for r, g in enumerate(m.groupers):
                name = 'layer%d r%.1f' % (k + 1, g.radius)
                self.names.append((name, k, g.nsample))
                g.register_forward_hook(self._group(name))
            m.register_forward_hook(self._centres(k))

    def _group(self, name):
        def hook(_, __, y):
            self.n[name] = self.first(y[:, :3]).sum(-1)     # (B, npoint)
        return hook

    def _centres(self, k):
        def hook(_, __, y):
            self.xyz[k] = y[0]
        return hook


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('/storage/item181'))
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--centres', choices=['fps', 'random'], default='fps')
    a = p.parse_args()
    from torch.utils.data import DataLoader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from pcdet.utils.adabn_utils import strided
    a.out.mkdir(parents=True, exist_ok=True)
    logger, cfg, t0 = common_utils.create_logger(None, rank=0), load_cfg(CFG), time.time()
    ds = {v: build(cfg, v, logger) for v in 'ST'}
    stem = {v: [Path(i['lidar_path']).stem for i in ds[v].infos] for v in 'ST'}
    assert stem['S'] == stem['T'], 'the two clouds must be the same frames in the same order'
    idx = strided(len(ds['S']), a.frames)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds['T'])
    model.cuda().eval()
    count, rec, seeds = Counter(model), {}, []
    if a.centres == 'random':       # layers 1 and 2 are the only callers (SAMPLE_METHOD_LIST: D-FPS, D-FPS, ctr_aware, ctr_aware)
        from pcdet.ops.pointnet2.pointnet2_batch_iassd import pointnet2_utils
        assert [m[0] for m in cfg.MODEL.BACKBONE_3D.SA_CONFIG.SAMPLE_METHOD_LIST if m] == ['D-FPS'] * 2 + ['ctr_aware'] * 2
        pointnet2_utils.furthest_point_sample = lambda xyz, n: random_centres(xyz, n, [s * 100000 + n for s in seeds])
    for seed, path in MODELS.items():
        model.load_params_from_file(filename=path, logger=logger, to_cpu=False)
        for v in 'ST':
            view = SeededView(ds[v], idx)
            for batch in DataLoader(view, batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=ds[v].collate_batch):
                load_data_to_gpu(batch)
                frames, pts = frame_ids(batch), batch['points']
                seeds[:] = frames.tolist()
                model(batch)
                for b in range(batch['batch_size']):
                    g = batch['gt_boxes'][b]
                    box = g[(g[:, 7] == 1) & (g[:, 3] > 0)]
                    q = torch.unique(pts[pts[:, 0] == b][:, 1:4], dim=0)
                    n_in = distinct_points_in(q, box).cpu().numpy()
                    rec.setdefault((seed, v, 'cars'), []).append(np.c_[np.full(len(box), frames[b]), np.arange(len(box)), n_in])
                    for name, k, ns in count.names:
                        n = count.n[name][b].float()
                        val = torch.stack([n, (n >= ns).float()], 1)
                        rec.setdefault((seed, v, name), []).append(car_mean(count.xyz[k][b], val, box, MARGIN, MARGIN))
                        rec.setdefault((seed, v, name, 'all'), []).append(val.mean(0).cpu().numpy())
                    if seed != 666:
                        continue
                    low = torch.tensor(np.asarray(ds[v].point_cloud_range[:3], dtype=np.float32), device=q.device)
                    size = torch.tensor(VOXEL, device=q.device)
                    c = torch.unique(torch.floor((q - low) / size + 1e-4).long(), dim=0).flip(1).cpu().numpy()     # z, y, x
                    for s in (1, 2, 3, 4):
                        c = down(c, zpad=s < 4) if s > 1 else c
                        n = torch.tensor(window_counts(c), device=q.device).float()
                        centre = (torch.tensor(c, device=q.device).float().flip(1) * 2 ** (s - 1)
                                  + torch.tensor([0, 0, 4 if s == 4 else 0], device=q.device) + 0.5) * size + low
                        half = [VOXEL[0] * 2 ** (s - 1) / 2, VOXEL[2] * 2 ** (s - 1) / 2]
                        rec.setdefault((seed, v, 'stage%d' % s), []).append(car_mean(centre, n[:, None], box, *half))
                        rec.setdefault((seed, v, 'stage%d' % s, 'all'), []).append(np.array([n.mean().item()]))
            logger.info('[item181] seed %d, cloud %s done, %.0f s' % (seed, v, time.time() - t0))

    res = {}
    for seed in MODELS:
        cars = {v: np.concatenate(rec[seed, v, 'cars']) for v in 'ST'}
        assert (cars['S'][:, :2] == cars['T'][:, :2]).all(), 'the cars of the two clouds must be the same'
        ok = (cars['S'][:, 2] >= MIN_POINTS) & (cars['T'][:, 2] >= MIN_POINTS)
        out = res[str(seed)] = {'frames': len(idx), 'cars': int(ok.sum()),
                                'points_per_car': [float(cars[v][ok, 2].mean()) for v in 'ST']}
        print('\nseed %d: %d frames, %d cars, points per car S %.0f, T %.0f' % (seed, len(idx), ok.sum(), *out['points_per_car']))
        print('%-12s %6s | on cars: S      T     T/S   full S  full T | all: S      T     T/S' % ('', 'cars'))
        names = [n[0] for n in count.names] + (['stage%d' % s for s in (1, 2, 3, 4)] if seed == 666 else [])
        for name in names:
            m = {v: [np.concatenate([x[i] for x in rec[seed, v, name]]) for i in (0, 1)] for v in 'ST'}
            use = ok & (m['S'][1] > 0) & (m['T'][1] > 0)
            c, al = {v: m[v][0][use].mean(0) for v in 'ST'}, {v: np.mean(rec[seed, v, name, 'all'], 0) for v in 'ST'}
            full = [float(c[v][1]) if len(c[v]) > 1 else float('nan') for v in 'ST']
            out[name] = {'cars': int(use.sum()), 'S': float(c['S'][0]), 'T': float(c['T'][0]), 'ratio': float(c['T'][0] / c['S'][0]),
                         'full': full, 'all_S': float(al['S'][0]), 'all_T': float(al['T'][0])}
            print('%-12s %6d |      %6.2f %6.2f  %5.2f  %6.2f  %6.2f |   %6.2f %6.2f  %5.2f'
                  % (name, use.sum(), c['S'][0], c['T'][0], out[name]['ratio'], *full, al['S'][0], al['T'][0], al['T'][0] / al['S'][0]))
        layers = sorted({n.split()[0] for n, _, _ in count.names})
        g = {l: float(np.mean([out[n]['ratio'] for n, _, _ in count.names if n.startswith(l)])) for l in layers}
        out['growth'], out['product'] = g, float(np.prod(list(g.values())))
        print('growth on cars per layer (mean of the two radii): %s, product %.2f'
              % (', '.join('%s %.2f' % x for x in g.items()), out['product']))
        alike = {l: float((np.mean([o['all_T'] / o['all_S'] for o in o_l]) - 1) / (np.mean([o['ratio'] for o in o_l]) - 1))
                 for l in layers for o_l in [[out[n] for n, _, _ in count.names if n.startswith(l)]]}
        out['alike'] = alike
        print('(growth over all centres - 1) / (growth on cars - 1): %s' % ', '.join('%s %.2f' % x for x in alike.items()))
        if seed == 666:
            out['product_stages123'] = float(np.prod([out['stage%d' % s]['ratio'] for s in (1, 2, 3)]))
            print('CenterPoint, stages 1 to 3, product %.2f' % out['product_stages123'])
    json.dump(res, open(a.out / ('group_counts%s.json' % ('_random' if a.centres == 'random' else '')), 'w'), indent=1)


if __name__ == '__main__':
    main()
