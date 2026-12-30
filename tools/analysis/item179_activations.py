"""Activations of one detector on three clouds of the same PandaSet-64 frames (ANALYSIS; experiments_md T05 item 179).

Why: under AdaBN most of IA-SSD's scan-pattern cost remains and most of CenterPoint's goes. AdaBN sets the mean and the
variance of every normalized channel over a whole cloud to the stored ones. What is left of a difference on the cars after that
is what the statistics cannot remove. This script records it. Nothing is trained and no detector is compared with another in one
feature space: every detector reads three clouds of the SAME frames, so scene, cars and ranges are equal.

    S   nuScenes-32's scan pattern on Pandar64 (RING_PATTERN, the scan-pattern run's training cloud)
    R   the same field of view, thinned at random to S's points per range bin (the random run's training cloud)
    T   the recorded Pandar64 cloud (the target, on which the paper's cost is scored)

and with two sets of normalization statistics: `stored` (as trained) and `own` (re-estimated on TRAIN frames of the cloud it
reads, i.e. AdaBN). Per car (real boxes, val split) and per layer the activations are averaged over the layer's locations inside
the box: occupied cells of the sparse backbone, cells of the BEV maps, sampled points of IA-SSD. The point draw is seeded per
frame, so both detectors and all seeds read the same thinned clouds.

    python analysis/item179_activations.py --rates            # CPU: the per-bin rates of R -> rates.npz (once)
    python analysis/item179_activations.py --models cp_scan_666 ia_scan_666 [--frames 320] [--stats_frames 1000]
Output: <out>/<model>.npz per model and <out>/<model>_bn_gap.json; read by analysis/item179_read.py.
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
from torch.utils.data import DataLoader, Dataset  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/'
VIEWS = {   # view: (config, dataset block)
    'cp': {'S': ('cfgs/da-ieee-access/centerpoint-ringpattern-pandaset2nuscenes.yaml', 'DATA_CONFIG'),
           'R': ('cfgs/da-ieee-access/centerpoint-global-fovcut-recount-latcount-pandaset2nuscenes.yaml', 'DATA_CONFIG'),
           'T': (A + 'factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-p-on-spin.yaml', 'DATA_CONFIG_TAR')},
    'ia': {'S': (A + 'item160/iassd-x4-ringpattern-pb24576-pandaset2nuscenes.yaml', 'DATA_CONFIG'),
           'R': (A + 'item98/iassd-x4-latcount-pb-pandaset2nuscenes.yaml', 'DATA_CONFIG'),
           'T': (A + 'item98/iassd-x4-pb-evalonly-on-pandar64.yaml', 'DATA_CONFIG_TAR')}}
MODEL_CFG = {d: VIEWS[d]['T'][0] for d in VIEWS}
W = '/home/koyama/data/wandb/run-%s/files/ckpt/checkpoint_epoch_115.pth'
MODELS = {  # the runs of the paper's factor swaps on PandaSet-64 (registry/reported_runs.csv): job, checkpoint
    'cp_scan_666': (28034, W % '20261010_193142-lf9c36yn'), 'cp_scan_667': (28279, W % '20261013_020122-ip52dd1a'),
    'cp_rand_666': (31539, W % '20261103_163544-li7j89q6'), 'cp_rand_667': (31550, W % '20261104_005205-e7w3kplr'),
    'cp_oracle_666': (26389, W % '20260928_054827-u2i837pw'), 'cp_oracle_667': (32124, W % '20261107_131332-1v4pelr3'),
    'ia_scan_666': (43404, W % '20261226_131107-r8sqcv8y'), 'ia_scan_667': (43405, W % '20261226_144653-1izhuzs9'),
    'ia_rand_666': (38611, W % '20261207_220047-bjogbivq'), 'ia_rand_667': (39298, W % '20261210_230134-ps140c9e'),
    'ia_oracle_666': (38487, W % '20261206_184725-jbn9qoph'), 'ia_oracle_667': (39783, W % '20261212_181721-ej4k7im1')}
BINS, MAX_DIST, SEED = 50, 75.0, 179
# CenterPoint's sparse stages: (z stride, z offset, x-y stride) of a cell's centre in input voxels. conv4 has no z padding and
# conv_out is a (3, 1, 1) kernel with stride 2 and no padding, so their centres are shifted by one input cell.
STAGE = {'conv_input': (1, 0, 1), 'conv1': (1, 0, 1), 'conv2': (2, 0, 2), 'conv3': (4, 0, 4), 'conv4': (8, 4, 8),
         'conv_out': (16, 12, 8)}
POINT_MARGIN = 0.1   # m, added to the half sizes of a box for IA-SSD's sampled points


# ---------------------------------------------------------------- geometry and pooling (tests/test_item179_activations.py)
def in_boxes(xyz, boxes, margin_xy=0.0, margin_z=None):
    """(K, N) mask: which positions lie in which box [x, y, z, dx, dy, dz, heading, ...]. margin_z None ignores the height."""
    d = xyz[None, :, :2] - boxes[:, None, :2]
    c, s = torch.cos(boxes[:, 6])[:, None], torch.sin(boxes[:, 6])[:, None]
    lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
    m = (lx.abs() <= boxes[:, None, 3] / 2 + margin_xy) & (ly.abs() <= boxes[:, None, 4] / 2 + margin_xy)
    if margin_z is not None:
        m &= (xyz[None, :, 2] - boxes[:, None, 2]).abs() <= boxes[:, None, 5] / 2 + margin_z
    return m


def pool(feat, mask):
    """Mean feature over the positions of each box (K, C), 0 where a box holds none, and the number of positions (K,)."""
    n = mask.sum(1)
    return (mask.to(feat.dtype) @ feat) / n.clamp(min=1)[:, None].to(feat.dtype), n


def cell_centres(index_zyx, stage, voxel, pc_range):
    """Metric centres (x, y, z) of a sparse stage's cells."""
    sz, oz, sxy = STAGE[stage]
    i = index_zyx.to(torch.float32)
    base = torch.stack([i[:, 2] * sxy, i[:, 1] * sxy, i[:, 0] * sz + oz], 1)
    return (base + 0.5) * voxel + pc_range[:3]


def bev_centres(h, w, stride, voxel, pc_range):
    """Metric centres (x, y) of a BEV map of h x w cells, row-major (y, x), as a (h * w, 3) array with z = 0."""
    y, x = torch.meshgrid(torch.arange(h, device=voxel.device), torch.arange(w, device=voxel.device), indexing='ij')
    out = torch.zeros(h * w, 3, device=voxel.device)
    out[:, 0] = (x.reshape(-1) * stride + 0.5) * voxel[0] + pc_range[0]
    out[:, 1] = (y.reshape(-1) * stride + 0.5) * voxel[1] + pc_range[1]
    return out


# ---------------------------------------------------------------- data
class SeededView(Dataset):
    """`ds` at `idx`, with numpy's generator seeded per frame: a frame's thinned cloud is the same in every model's pass."""

    def __init__(self, ds, idx, seed=SEED):
        self.ds, self.idx, self.seed = ds, list(idx), seed
        self.collate_batch = ds.collate_batch

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        np.random.seed((self.seed * 1000003 + self.idx[i]) % (2 ** 32))
        out = self.ds[self.idx[i]]
        out['item179_index'] = self.idx[i]
        return out


def load_cfg(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    c = EasyDict()
    cfg_from_yaml_file(path, c)
    return c


def build_view(det, view, split, rates, logger):
    """The eval-mode dataset (no augmentation) of one cloud. split: 'train' (statistics) or 'val' (activations)."""
    import copy
    from pcdet.datasets import __all__ as DATASETS
    path, key = VIEWS[det][view]
    c = load_cfg(path)
    block = copy.deepcopy(c[key])
    if split == 'train':
        block.DATA_SPLIT['test'], block.INFO_PATH['test'] = block.DATA_SPLIT['train'], block.INFO_PATH['train']
    ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=c.CLASS_NAMES, root_path=None, training=False, logger=logger,
                                 model_ontology=c.get('ONTOLOGY', None))
    if view in ('S', 'R'):
        assert (ds.ring_pattern_cfg is not None) == (view == 'S') and (ds.ring_fov_cut_cfg is not None) == (view == 'R')
        ds.ring_fov_cut_at_eval = True      # apply the training row's ring cut to the evaluation cloud (dataset attribute only)
    if view == 'R' and rates is not None:
        ds.data_processor.set_hist_dist(rates['src'], rates['tgt'], max_dist=MAX_DIST)
    return ds


def loader_of(ds, n, batch, workers):
    from pcdet.utils.adabn_utils import strided
    view = SeededView(ds, strided(len(ds), n))
    return DataLoader(view, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=ds.collate_batch, pin_memory=True)


def measure_rates(out, frames, workers, logger):
    """The random view's per-bin histograms: FOV-cut Pandar64 (src) and the scan-pattern view (tgt), points inside the grid."""
    from pcdet.datasets.point_calibration import points_in_grid
    hist = {}
    for name, view in (('src', 'R'), ('tgt', 'S')):
        ds = build_view('cp', view, 'train', None, logger)
        total, used = np.zeros(BINS), 0
        for b in loader_of(ds, frames, 4, workers):
            p = b['points']
            for k in range(b['batch_size']):
                q = points_in_grid(p[p[:, 0] == k][:, 1:], ds.point_cloud_range)
                r = np.clip(np.linalg.norm(q[:, :2], axis=1), 0, MAX_DIST - 1e-4)
                total += np.histogram(r, bins=np.linspace(0, MAX_DIST, BINS + 1))[0]
                used += 1
        hist[name] = total / used
        logger.info('[item179] %s: %d frames, %.0f points per frame inside the grid' % (view, used, hist[name].sum()))
    np.savez(out / 'rates.npz', **hist)
    rate = hist['tgt'] / np.maximum(hist['src'], 1e-9)
    logger.info('[item179] rate %.3f..%.3f (31539 logged 0.08..0.42, 96513 and 15377 points)' % (rate.min(), rate.max()))


# ---------------------------------------------------------------- model
def get_stats(model):
    from pcdet.utils import adabn_utils
    return {n: tuple(t.clone() for t in adabn_utils._stats(m)) for n, m in adabn_utils.bn_layers(model)}


def set_stats(model, stats):
    from pcdet.utils import adabn_utils
    for n, m in adabn_utils.bn_layers(model):
        for dst, src in zip(adabn_utils._stats(m), stats[n]):
            dst.copy_(src)


class Recorder:
    """Forward hooks that keep (positions, batch index, features) of every recorded layer of one forward pass."""

    def __init__(self, model, det, voxel, pc_range):
        self.out, self.voxel, self.pc = {}, voxel, pc_range
        if det == 'cp':
            for name in STAGE:
                getattr(model.backbone_3d, name).register_forward_hook(self._sparse(name))
            model.backbone_2d.blocks[0].register_forward_hook(self._bev('bev_block'))
            model.backbone_2d.deblocks[0].register_forward_hook(self._bev('bev_up'))
            model.dense_head.shared_conv.register_forward_hook(self._bev('head_shared'))
            self.layers = list(STAGE) + ['bev_block', 'bev_up', 'head_shared']
        else:
            self.layers = []
            bb = model.backbone_3d
            for k, m in enumerate(bb.SA_modules):
                if bb.layer_types[k] != 'SA_Layer':
                    continue
                if m.aggregation_layer is not None:     # the maxima over the balls, before the 1 x 1 layer behind them
                    m.aggregation_layer.register_forward_pre_hook(self._pre('sa%d_max' % (k + 1)))
                    self.layers.append('sa%d_max' % (k + 1))
                m.register_forward_hook(self._points('sa%d' % (k + 1)))
                self.layers.append('sa%d' % (k + 1))

    def _sparse(self, name):
        def hook(_, __, y):
            idx = y.indices
            size = self.voxel * torch.tensor([STAGE[name][2], STAGE[name][2], STAGE[name][0]], device=self.voxel.device)
            self.out[name] = (cell_centres(idx[:, 1:], name, self.voxel, self.pc), idx[:, 0].long(), y.features,
                              float(size[0]) / 2, float(size[2]) / 2)
        return hook

    def _bev(self, name):
        def hook(_, __, y):
            b, c, h, w = y.shape
            stride = int(round(float((self.pc[3] - self.pc[0]) / self.voxel[0]) / w))
            pos = bev_centres(h, w, stride, self.voxel, self.pc)
            self.out[name] = (pos, None, y, float(self.voxel[0]) * stride / 2, None)
        return hook

    def _pre(self, name):
        def hook(_, x):
            self.out[name] = x[0]                       # (B, C, N); its positions follow from the module's own hook
        return hook

    def _points(self, name):
        def hook(_, __, y):
            xyz, feat = y[0], y[1]
            self.out[name] = (xyz, 'batched', feat, POINT_MARGIN, POINT_MARGIN)
            if isinstance(self.out.get(name + '_max'), torch.Tensor):
                self.out[name + '_max'] = (xyz, 'batched', self.out[name + '_max'], POINT_MARGIN, POINT_MARGIN)
        return hook

    def sample(self, name, b):
        """(positions (N, 3), features (N, C), margin_xy, margin_z) of sample b."""
        pos, bi, f, mxy, mz = self.out[name]
        if bi is None:
            return pos, f[b].flatten(1).t(), mxy, mz
        if isinstance(bi, str):
            return pos[b], f[b].t(), mxy, mz
        keep = bi == b
        return pos[keep], f[keep], mxy, mz


def clone_batch(batch):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def frame_ids(batch):
    """The frame indices of a batch, also after load_data_to_gpu has moved them (np.asarray fails on such a tensor)."""
    v = batch['item179_index']
    return np.array(v.tolist() if torch.is_tensor(v) else list(v), dtype=np.int64)


def distinct_points_in(points, boxes):
    return in_boxes(torch.unique(points, dim=0), boxes, 0.0, 0.0).sum(1)


@torch.no_grad()
def run_model(name, args, rates, logger):
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import adabn_utils
    det = name.split('_')[0]
    c = load_cfg(MODEL_CFG[det])
    val = {v: build_view(det, v, 'val', rates, logger) for v in 'SRT'}
    model = build_network(model_cfg=c.MODEL, num_class=len(c.CLASS_NAMES), dataset=val['T'])
    model.load_params_from_file(filename=MODELS[name][1], logger=logger, to_cpu=False)
    model.cuda().eval()
    ds = val['T']
    voxel = torch.tensor([0.1, 0.1, 0.15], device='cuda')
    pc = torch.tensor(np.asarray(ds.point_cloud_range, dtype=np.float32), device='cuda')

    stats, gaps, t0 = {'stored': get_stats(model)}, {}, time.time()
    for v in 'SRT':
        n = args.stats_frames if v == 'T' else args.stats_frames_thinned
        saved = adabn_utils.reestimate_bn(model, loader_of(build_view(det, v, 'train', rates, logger), n, 4, args.workers), None)
        gaps[v] = adabn_utils.bn_gap(model, saved)
        stats[v] = get_stats(model)
        set_stats(model, stats['stored'])
        logger.info('[item179] %s: statistics on %s from %d frames, mean shift %.3f, %.0f s'
                    % (name, v, n, np.mean([g['mean_shift'] for g in gaps[v].values()]), time.time() - t0))
    json.dump(gaps, open(args.out / (name + '_bn_gap.json'), 'w'), indent=1)

    rec, res = Recorder(model, det, voxel, pc), {}
    for v in 'SRT':
        cars, acts, glob = [], {}, {}
        for batch in loader_of(val[v], args.frames, args.batch, args.workers):
            load_data_to_gpu(batch)
            frames = frame_ids(batch)
            boxes = [g[(g[:, 7] == 1) & (g[:, 3] > 0)] for g in batch['gt_boxes']]
            pts = batch['points']
            for b in range(batch['batch_size']):
                n_in = distinct_points_in(pts[pts[:, 0] == b][:, 1:4], boxes[b])
                cars.append(np.c_[np.full(len(boxes[b]), frames[b]), n_in.cpu().numpy(), boxes[b][:, :7].cpu().numpy()])
            for st in ('stored', 'own'):
                set_stats(model, stats['stored'] if st == 'stored' else stats[v])
                rec.out.clear()
                model(clone_batch(batch))
                for layer in rec.layers:
                    for b in range(batch['batch_size']):
                        pos, feat, mxy, mz = rec.sample(layer, b)
                        feat = feat.float()
                        a, n = pool(feat, in_boxes(pos, boxes[b], mxy, mz))
                        acts.setdefault((layer, st), []).append((a.half().cpu().numpy(), n.cpu().numpy()))
                        g = glob.setdefault((layer, st), [0, 0.0, 0.0])
                        g[0] += len(feat); g[1] = g[1] + feat.double().sum(0); g[2] = g[2] + (feat.double() ** 2).sum(0)
        set_stats(model, stats['stored'])
        res['%s|cars' % v] = np.concatenate(cars).astype(np.float32)
        for (layer, st), parts in acts.items():
            k = '%s|%s|%s' % (v, layer, st)
            res[k + '|act'] = np.concatenate([p[0] for p in parts])
            res[k + '|n'] = np.concatenate([p[1] for p in parts]).astype(np.int32)
            n, s, q = glob[(layer, st)]
            res[k + '|gmean'], res[k + '|gsq'] = (s / n).cpu().numpy(), (q / n).cpu().numpy()
        logger.info('[item179] %s: %s done, %d cars, %.0f s' % (name, v, len(res['%s|cars' % v]), time.time() - t0))
    res['layers'] = np.array(rec.layers)
    np.savez(args.out / (name + '.npz'), **res)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('/storage/item179'))
    p.add_argument('--rates', action='store_true')
    p.add_argument('--models', nargs='*', default=[])
    p.add_argument('--frames', type=int, default=320)
    p.add_argument('--stats_frames', type=int, default=1000)
    p.add_argument('--stats_frames_thinned', type=int, default=500)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    from pcdet.utils import common_utils
    args.out.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(None, rank=0)
    if args.rates:
        measure_rates(args.out, args.stats_frames, args.workers, logger)
    if args.models:
        rates = dict(np.load(args.out / 'rates.npz'))
        for name in args.models:
            path = MODELS[name][1].replace('/home/koyama/data', '/storage')
            MODELS[name] = (MODELS[name][0], path)
            run_model(name, args, rates, logger)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
