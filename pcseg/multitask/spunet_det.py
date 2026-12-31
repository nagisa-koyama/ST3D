"""SpUNet with CenterPoint's detection head: the multi-task model that starts from the segmentation network
(experiments_md 20261230_02 §5; the one that starts from the detector is model.py).

Shared trunk: SpUNet's encoder (stem and four strided stages). Segmentation keeps SpUNet's decoder. Detection reads the
bottleneck (256 channels, 16 voxels = 0.8 m a cell, the cell of CenterPoint's conv4 in BEV): one sparse convolution folds
its 8 height cells into 2, which gives the 256 BEV channels CenterPoint's BEV backbone reads, then that backbone and
CenterHead exactly as the detection row's config builds them. The encoder never sees the detection range: a point outside it
is segmented as in the segmentation row, and only its cells are left out of the BEV map.

Called without detect=True the model IS SpUNet, so engine.evaluate, tta and adabn run on it unchanged, and its state dict is
SpUNet's plus 'det.*'. The detection modules are built from a forked random state: SpUNet's initial weights, the frame order
and the augmentation draws are those of the segmentation row with the same seed.
"""
import math
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import spconv.pytorch as spconv

from pcdet.models import dense_heads
from pcdet.models.backbones_2d import BaseBEVBackbone

from ..engine import all_reduce_sum, cone_mask, metrics_from_matrix, rank_world, to_device, train_loss
from ..losses_metrics import ConfusionMatrix
from ..spunet import SpUNet
from ..waymo_box_types import MARK, check_checkpoint
from .grads import MODES, two_task_backward
from .seg_boxes import STRIDE

TASKS = ('joint', 'det')
KEYS = ('grid_coord', 'feat', 'offset', 'segment', 'bev_cell0', 'bev_shift', 'gt_boxes')
FOLD = 4                                     # height cells per BEV slice


class BevDetector(nn.Module):
    def __init__(self, det_cfg, in_channels, grid_size, compress=128):
        super().__init__()
        r = np.asarray(det_cfg.DATA_CONFIG.POINT_CLOUD_RANGE, dtype=np.float32)
        voxel = next(p.VOXEL_SIZE for p in det_cfg.DATA_CONFIG.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels')
        cell = grid_size * STRIDE
        size = (r[3:] - r[:3]) / cell
        nx, ny = (int(round(float(v))) for v in size[:2])
        nz = FOLD * math.ceil(float(size[2]) / FOLD - 1e-6)
        stride = det_cfg.MODEL.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE
        up = det_cfg.MODEL.BACKBONE_2D.UPSAMPLE_STRIDES[0] / det_cfg.MODEL.BACKBONE_2D.LAYER_STRIDES[0]
        if abs(size[0] - nx) > 1e-3 or abs(size[1] - ny) > 1e-3 or abs(cell / up - voxel[0] * stride) > 1e-6:
            raise ValueError('a %.2f m bottleneck cell does not fit the range %s and the head stride %s x %s m'
                             % (cell, r, stride, voxel[0]))
        if compress * nz // FOLD != det_cfg.MODEL.MAP_TO_BEV.NUM_BEV_FEATURES:
            raise ValueError('%d x %d BEV channels, the BEV backbone reads %d'
                             % (compress, nz // FOLD, det_cfg.MODEL.MAP_TO_BEV.NUM_BEV_FEATURES))
        self.register_buffer('size', torch.tensor([nx, ny, nz]), persistent=False)
        self.compress = spconv.SparseSequential(                          # z, y, x from here on, as in pcdet
            spconv.SparseConv3d(in_channels, compress, (FOLD, 1, 1), stride=(FOLD, 1, 1), bias=False),
            nn.BatchNorm1d(compress, eps=1e-3, momentum=0.01), nn.ReLU())
        self.backbone_2d = BaseBEVBackbone(det_cfg.MODEL.BACKBONE_2D, compress * nz // FOLD)
        names = list(det_cfg.CLASS_NAMES)
        self.head = dense_heads.__all__[det_cfg.MODEL.DENSE_HEAD.NAME](
            model_cfg=det_cfg.MODEL.DENSE_HEAD, input_channels=self.backbone_2d.num_bev_features, num_class=len(names),
            class_names=names, grid_size=np.round((r[3:] - r[:3]) / np.asarray(voxel)).astype(np.int64),
            point_cloud_range=r, voxel_size=voxel, predict_boxes_when_training=False)

    def bev(self, x, cell0):
        """[B, C, ny, nx]: the bottleneck's cells inside the detection range, folded in height."""
        idx = x.indices.long()
        c = idx[:, 1:] - cell0[idx[:, 0]]
        keep = ((c >= 0) & (c < self.size)).all(1)
        nx, ny, nz = self.size.tolist()
        zyx = torch.cat([idx[:, :1], c.flip(1)], dim=1)[keep].int().contiguous()
        y = self.compress(spconv.SparseConvTensor(x.features[keep].float(), zyx, [nz, ny, nx], x.batch_size)).dense()
        return y.reshape(y.shape[0], -1, ny, nx)

    def forward(self, x, batch):
        d = self.backbone_2d({'spatial_features': self.bev(x, batch['bev_cell0']), 'batch_size': x.batch_size})
        if self.training:
            d['gt_boxes'] = batch['gt_boxes'].clone()                     # CenterHead rewrites labels in place
        d = self.head(d)
        if self.training:
            return self.head.get_loss()
        out = d['final_box_dicts']
        for k, p in enumerate(out):                                       # detector frame -> the cloud's
            p['pred_boxes'] = torch.cat([p['pred_boxes'][:, :3] + batch['bev_shift'][k], p['pred_boxes'][:, 3:]], dim=1)
        return out


class SpUNetDetector(SpUNet):
    def __init__(self, det_cfg, task, grid_size, box_types=False, **kw):
        """box_types: trained on Waymo boxes split by point labels (waymo_box_types.py, W->N alone). The state dict then carries MARK,
        so the checkpoint loads into no other row's model."""
        if task not in TASKS:
            raise ValueError('task %r not in %s' % (task, TASKS))
        super().__init__(**kw)
        self.task = task
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            self.det = BevDetector(det_cfg, kw['channels'][self.num_stages - 1], grid_size)
        self.box_types = bool(box_types)
        if self.box_types:
            self.register_buffer(MARK, torch.ones((), dtype=torch.uint8))
        if task == 'det':                    # the decoder is built, so the encoder starts from the same weights, never run
            for p in self.parameter_split()[2]:
                p.requires_grad_(False)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kw):
        check_checkpoint(prefix + MARK in state_dict, self.box_types)
        super()._load_from_state_dict(state_dict, prefix, *args, **kw)

    def trunk_groups(self):
        g = OrderedDict(stem=list(self.conv_input.parameters()))
        for s in range(self.num_stages):
            g['stage%d' % (s + 1)] = list(self.down[s].parameters()) + list(self.enc[s].parameters())
        return g

    def parameter_split(self):
        """(shared trunk, detection only, segmentation only): a partition of the parameters."""
        shared = [p for g in self.trunk_groups().values() for p in g]
        taken = {id(p) for p in shared} | {id(p) for p in self.det.parameters()}
        return shared, list(self.det.parameters()), [p for p in self.parameters() if id(p) not in taken]

    def forward(self, batch, detect=False):
        if not detect:
            return super().forward(batch)
        skips = self.encode(batch)
        out = {} if self.task == 'det' else {'logits': self.decode(skips)}
        # Single precision: the focal loss and spconv's evaluation path (engine.evaluate) need it.
        with torch.autocast('cuda', enabled=False):
            d = self.det(skips[-1], batch)
        if self.training:
            out['det'], out['tb'] = d
        else:
            out['boxes'] = d
        return out


def train_one_epoch(model, loader, optimizer, scheduler, scaler, epoch, device, amp=True, clip_grad=None, log_every=50,
                    log_fn=None, logger=None, max_iters=None, global_mean=False, weight=1.0, mode='sum',
                    measure_every=50):
    """engine.train_one_epoch with the detection loss added, `weight` times. Every measure_every steps under the sum, and
    at every step under PCGrad, the two gradients are taken apart on the shared trunk (grads.py)."""
    if mode not in MODES:
        raise ValueError('unknown gradient mode %r (known %s)' % (mode, MODES))
    _, world = rank_world()
    core = model.module if hasattr(model, 'module') else model
    joint = core.task == 'joint'
    shared, own_det, own_seg = core.parameter_split()
    model.train()
    if hasattr(loader.sampler, 'set_epoch'):
        loader.sampler.set_epoch(epoch)
    t_data = t_step = 0.0
    sums, n_it, n_frames = {}, 0, 0
    end = time.time()
    for it, batch in enumerate(loader):
        if max_iters is not None and it >= max_iters:
            break
        batch = to_device(batch, device, KEYS)
        t0 = time.time()
        t_data += t0 - end
        step = epoch * len(loader) + it
        split = joint and (mode == 'pcgrad' or (measure_every > 0 and step % measure_every == 0))
        if world > 1:
            model.require_backward_grad_sync = not split                  # before the forward: DDP arms its hooks there
        with torch.autocast('cuda', enabled=amp):
            out = model(batch, detect=True)
        loss_det = weight * out['det']
        row = {'det': all_reduce_sum(out['det'].detach().clone()) / world}
        if joint:
            loss_seg = train_loss(out['logits'].float(), batch['segment'], global_mean)
            row['seg'] = all_reduce_sum(loss_seg.detach().clone()) / world
        row = {k: float(v) for k, v in row.items()}
        if not all(np.isfinite(v) for v in row.values()):
            raise FloatingPointError('non-finite loss %s at epoch %d iteration %d (%s)' % (row, epoch, it, batch['frame_key']))
        optimizer.zero_grad(set_to_none=True)
        if split:
            scale = scaler.get_scale()
            stats = two_task_backward(scaler.scale(loss_det), scaler.scale(loss_seg), shared, own_det, own_seg, mode,
                                      core.trunk_groups())
            stats.update({k: v / scale for k, v in stats.items() if k.startswith('norm_')})
            if all(np.isfinite(v) for v in stats.values()):               # an overflowed step is skipped by the scaler
                row.update({'grad/' + k: v for k, v in stats.items()})
        else:
            scaler.scale(loss_det + loss_seg if joint else loss_det).backward()
        if clip_grad:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        torch.cuda.synchronize(device)
        end = time.time()
        t_step += end - t0
        row['loss'] = weight * row['det'] + row.get('seg', 0.0)
        for k, v in row.items():
            s = sums.setdefault(k, [0.0, 0])
            s[0] += v
            s[1] += 1
        n_it += 1
        n_frames += len(batch['frame_key'])
        if log_every and it % log_every == 0:
            lr = optimizer.param_groups[0]['lr']
            if logger is not None:
                logger.info('epoch %d iter %d/%d %s lr %.6f data %.3fs step %.3fs'
                            % (epoch, it, len(loader), ' '.join('%s %.4g' % kv for kv in row.items()), lr,
                               t_data / n_it, t_step / n_it))
            if log_fn is not None:
                log_fn(dict({'train/' + k: v for k, v in row.items()}, **{
                    'train/lr': lr, 'train/epoch': epoch, 'train/amp_scale': scaler.get_scale(),
                    'train/hm_loss': out['tb'].get('hm_loss_head_0', float('nan')),
                    'train/loc_loss': out['tb'].get('loc_loss_head_0', float('nan'))}))
    means = {k: s / c for k, (s, c) in sums.items()}
    if logger is not None:
        logger.info('epoch %d means: %s' % (epoch, ' '.join('%s %.4g' % kv for kv in means.items())))
    t = torch.tensor([t_data, t_step, n_frames], dtype=torch.float64, device=device)
    all_reduce_sum(t)
    return {'loss': means.get('loss', float('nan')), 'iters': n_it, 'data_s': float(t[0] / world),
            'step_s': float(t[1] / world), 'frames': int(t[2]), 'means': means}


def no_evaluation(model, loader, class_names, device, shift=None, cone=None):
    """engine.evaluate's place in a detection-only row, whose decoder is untrained: no point is scored. The one number a
    loader draws from torch's generator is still drawn, so the later epochs see the joint row's samples."""
    torch.empty((), dtype=torch.int64).random_()
    out, mats = {'val/frames': 0}, {}
    for k in ('point', 'voxel') + (('cone',) if cone is not None else ()):
        mats[k] = np.zeros((len(class_names),) * 2, dtype=np.int64)
        out.update(metrics_from_matrix(mats[k], class_names, 'val_' + k))
    return out, mats


def box_annos(ds, frame_keys, predictions):
    """The metric's records of a batch: ST3D's own, from boxes in the axes of its annotations."""
    p = [dict(x, pred_boxes=ds.to_box_frame(x['pred_boxes'])) for x in predictions]
    return ds.boxes.generate_prediction_dicts({'frame_id': frame_keys}, p, ds.boxes.class_names)


def box_metrics(boxes, annos, cone):
    """{'all': .., 'cone': ..} of (text, AP dict). A config that asks for the cone itself (PandarGT) has no 'all'."""
    if not hasattr(boxes, 'pandaset_infos'):                             # nuScenes' metric cuts no cone
        return {'all': boxes.evaluation(annos, boxes.class_names, eval_metric='kitti')}
    cfg, own = boxes.dataset_cfg, bool(boxes.dataset_cfg.get('EVAL_FOV_FILTER', False))
    if own:
        return {'cone': boxes.evaluation(annos, boxes.class_names, eval_metric='kitti')}
    out = {'all': boxes.evaluation(annos, boxes.class_names, eval_metric='kitti')}
    cfg.update(EVAL_FOV_FILTER=True, EVAL_FOV_DEGREE=cone[0], EVAL_FOV_HEADING=cone[1])
    out['cone'] = boxes.evaluation(annos, boxes.class_names, eval_metric='kitti')
    cfg.EVAL_FOV_FILTER = False
    return out


@torch.no_grad()
def score(model, loader, class_names, device, out_dir, logger, cone=(60.0, 0.0)):
    """Both tasks on the val split (a PandasetSegBoxes or NuScenesSegBoxes in eval mode). Points: engine.evaluate's matrices, on
    the labelled sequences. Boxes: ST3D's evaluation of the data set on every frame (box_metrics). Writes metrics.json and result.pkl on rank 0."""
    import pickle
    from ..engine import write_json
    rank, world = rank_world()
    core = model.module if hasattr(model, 'module') else model
    core.eval()
    ds = loader.dataset
    joint = core.task == 'joint'
    n = len(class_names)
    mats = {k: ConfusionMatrix(n) for k in ('point', 'voxel', 'cone')}
    annos, t0 = [], time.time()
    for batch in loader:
        out = core(to_device(batch, device, KEYS), detect=True)
        if joint:
            pred = out['logits'].float().argmax(1)
            pt, seg = pred[batch['inverse'].to(device)].cpu().numpy(), batch['origin_segment'].numpy()
            mats['voxel'].update(pred.cpu().numpy(), batch['segment'].numpy())
            mats['point'].update(pt, seg)
            m = cone_mask(batch['origin_coord'].numpy()[:, :2] - ds.shift[:2], *cone)
            mats['cone'].update(pt[m], seg[m])
        annos += box_annos(ds, batch['frame_key'], out['boxes'])
    metrics = {}
    if joint:
        summed = {k: all_reduce_sum(torch.as_tensor(m.mat, device=device)).cpu().numpy() for k, m in mats.items()}
        for k, m in summed.items():
            metrics.update(metrics_from_matrix(m, class_names, 'val_' + k))
        metrics['matrices'] = {k: m.tolist() for k, m in summed.items()}
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, annos)
        annos = [a for p in parts for a in p]
    if rank != 0:
        return metrics
    order = {f: k for k, f in enumerate(ds.keys())}
    annos.sort(key=lambda a: order[a['frame_id']])
    if [a['frame_id'] for a in annos] != list(order):
        raise RuntimeError('%d predictions for %d frames' % (len(annos), len(order)))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'result.pkl', 'wb') as f:
        pickle.dump(annos, f)
    torch.cuda.empty_cache()                                             # the metric runs in numba's own CUDA context
    for name, (text, ap) in box_metrics(ds.boxes, annos, cone).items():
        logger.info('boxes, %s, %d frames:\n%s' % (name, len(annos), text))
        metrics.update({'det_%s/%s' % (name, k): float(v) for k, v in ap.items()})
    metrics.update(frames=len(annos), boxes=int(sum(len(a['name']) for a in annos)), seconds=time.time() - t0)
    write_json(out_dir / 'metrics.json', metrics)
    if joint:
        logger.info('points: mIoU %.4f, in the cone %.4f' % (metrics['val_point/miou'], metrics['val_cone/miou']))
    return metrics


RIDERS = {'Cyclist': ('bicyclist',), 'bicycle': ('bicyclist',), 'motorcycle': ('motorcyclist',)}    # Waymo and SemanticKITTI label the
#                                              rider apart from the bicycle
SAME_NAME = {c: (c,) for c in ('car', 'truck', 'bus', 'motorcycle', 'pedestrian', 'bicycle')}         # a head in nuScenes' vocabulary


def boxes_dump(ds, n_frames=4, seed=0):
    """engine.target_dump for the boxes of a few augmented samples: per detection class the boxes, the labelled voxels
    inside them and the share whose point label matches. Points and boxes are augmented by different code, so a low share
    means one of them lost the other. In the cloud's frame, i.e. with the BEV shift taken off again."""
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from .engine import BOX_CLASSES
    of_box = dict(BOX_CLASSES, **SAME_NAME)
    names, rows, state = ds.class_map.names, [], np.random.get_state()
    np.random.seed(seed)
    for i in np.linspace(0, len(ds) - 1, num=min(n_frames, len(ds))).round().astype(int):
        s = ds[int(i)]
        row = {'frame': s['frame_key'], 'bev_cell0': s['bev_cell0'].tolist(), 'bev_shift': s['bev_shift'].tolist()}
        for j, c in enumerate(ds.boxes.class_names):
            b = s['gt_boxes'][s['gt_boxes'][:, 7] == j + 1, :7].copy()
            row[c] = {'boxes': len(b)}
            if len(b):
                b[:, :3] += s['bev_shift']
                xyz = torch.from_numpy(np.ascontiguousarray(s['feat'][:, :3]))
                m = points_in_boxes_cpu(xyz, torch.from_numpy(b)).numpy().any(0) & (s['segment'] >= 0)
                riders = [x for x in RIDERS.get(c, ()) if x in names]    # a class of its own in some vocabularies
                ok = np.isin(s['segment'], [names.index(x) for x in list(of_box[c]) + riders])
                row[c].update(labelled_voxels=int(m.sum()), matching=int((m & ok).sum()))
        if (s['gt_boxes'][:, 7] < 0).any():
            row['ignored'] = int((s['gt_boxes'][:, 7] < 0).sum())
        rows.append(row)
    np.random.set_state(state)
    return rows
