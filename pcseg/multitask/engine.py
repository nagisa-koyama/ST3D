"""Training loop, target dump and checkpoints of the multi-task rows.

The detection side of a step is ST3D's train_one_epoch, in its order: next batch, scheduler step, forward, backward,
clip, optimiser step. Only the backward differs, and only when it has to (grads.py).
"""
import os
import time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from pcdet.models import load_data_to_gpu

from .. import IGNORE
from ..engine import all_reduce_sum, rank_world
from .grads import two_task_backward

# The segmentation classes a detection class's boxes may hold, for the alignment check of the dump only.
BOX_CLASSES = {'Car': ('car', 'truck'), 'Pedestrian': ('pedestrian',), 'Cyclist': ('bicycle', 'motorcycle')}


def train_one_epoch(model, loader, optimizer, lr_scheduler, it, epoch, opt_cfg, mtl_cfg, logger=None, log_fn=None,
                    max_iters=None, log_every=50):
    """One pass over `loader`; returns (accumulated iterations, epoch means)."""
    _, world = rank_world()
    core = model.module if hasattr(model, 'module') else model
    shared, own_det, own_aux = core.parameter_split()
    aux = core.aux_task                                                  # 'seg', 'occ' or None
    seg_only = bool(getattr(core, 'seg_only', False))                   # the second task alone (model.py)
    joint = aux is not None and not seg_only
    mode = mtl_cfg.get('GRADIENT', 'sum')
    weight = float(mtl_cfg.get({'seg': 'SEG_WEIGHT', 'occ': 'OCC_WEIGHT', None: ''}[aux], 1.0))
    measure_every = int(mtl_cfg.get('MEASURE_EVERY', 50))
    if hasattr(loader.sampler, 'set_epoch'):
        loader.sampler.set_epoch(epoch)
    sums, t_data, t_step, n = {}, 0.0, 0.0, 0
    end = time.time()
    for k, batch in enumerate(loader):
        if max_iters is not None and k >= max_iters:
            break
        t0 = time.time()
        t_data += t0 - end
        lr_scheduler.step(it)
        model.train()
        load_data_to_gpu(batch)
        # Per-task gradients are taken every step under PCGrad, every MEASURE_EVERY steps under the sum.
        split = joint and (mode == 'pcgrad' or (measure_every > 0 and it % measure_every == 0))
        if world > 1:
            model.require_backward_grad_sync = not split                 # before the forward: DDP arms its hooks there
        losses, tb, _ = model(batch)
        core.update_global_step()
        loss_det = None if seg_only else losses['det'].mean()
        row = {} if seg_only else {'loss_det': float(loss_det)}
        optimizer.zero_grad()
        if joint or seg_only:
            loss_aux = weight * losses[aux]
            row['loss_' + aux] = float(all_reduce_sum(losses[aux].detach().clone())) / world
            if aux == 'seg':
                row['labelled_voxels'] = float((batch['seg_voxel_label'] != IGNORE).sum())
            else:
                row['occ_queries'] = float(len(batch['occ_queries']))
                for name, (right, m) in zip(('free', 'free_near', 'occupied'), core.occ_counts.tolist()):
                    if m:
                        row['occ_right_' + name] = right / m
        for name, v in row.items():
            if not np.isfinite(v):
                raise FloatingPointError('non-finite %s at epoch %d iteration %d' % (name, epoch, k))
        if split:
            stats = two_task_backward(loss_det, loss_aux, shared, own_det, own_aux, mode, core.trunk_groups(),
                                      names=('det', aux))
            row.update({'grad/' + a: v for a, v in stats.items()})
        elif seg_only:
            loss_aux.backward()
        elif joint:
            (loss_det + loss_aux).backward()
        else:
            loss_det.backward()
        row['grad_norm'] = float(clip_grad_norm_(model.parameters(), opt_cfg.GRAD_NORM_CLIP))
        optimizer.step()
        it += 1
        n += 1
        end = time.time()
        t_step += end - t0
        for a, v in row.items():
            s = sums.setdefault(a, [0.0, 0])
            s[0] += v
            s[1] += 1
        if log_every and k % log_every == 0:
            lr = float(optimizer.lr)
            if logger is not None:
                logger.info('epoch %d iter %d/%d %s lr %.6f data %.3fs step %.3fs'
                            % (epoch, k, len(loader), ' '.join('%s %.4g' % x for x in row.items()), lr, t_data / n,
                               t_step / n))
            if log_fn is not None:
                log_fn(dict({'train/' + a: v for a, v in row.items()}, **{'train/lr': lr, 'train/epoch': epoch,
                            'train/hm_loss': tb.get('hm_loss_head_0', float('nan')),
                            'train/loc_loss': tb.get('loc_loss_head_0', float('nan'))}))
    means = {a: s / c for a, (s, c) in sums.items()}
    means.update(data_s=t_data, step_s=t_step, iters=n)
    return it, means


def target_dump(dataset, n_frames=4, seed=0):
    """Both tasks' training targets for a few AUGMENTED samples (bug_prevention_checklist rule 4): boxes and labelled
    voxels per class, and, per detection class, the share of labelled voxels inside its boxes that carry a matching
    point label. Boxes and labels move through the augmentation by different paths, so a low share means one of them
    lost its points."""
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    names = None if dataset.class_map is None else dataset.class_map.names
    rows = []
    state = np.random.get_state()
    np.random.seed(seed)
    for i in np.linspace(0, len(dataset) - 1, num=min(n_frames, len(dataset))).round().astype(int):
        s = dataset[int(i)]
        info = dataset.pandaset_infos[int(i)]
        row = {'frame': '%s/%02d' % (info['sequence'], int(info['frame_idx'])), 'points': int(len(s['points'])),
               'voxels': int(len(s['voxels'])), 'features': int(s['voxels'].shape[-1]),
               'boxes': {c: int((s['gt_boxes'][:, 7] == j + 1).sum()) for j, c in enumerate(dataset.class_names)}}
        if names is not None:
            lab = s['seg_voxel_label']
            row['ignored_voxels'] = int((lab == IGNORE).sum())
            row['voxel_labels'] = {names[c]: int((lab == c).sum()) for c in range(len(names)) if (lab == c).any()}
            xyz = torch.from_numpy(np.ascontiguousarray(s['voxels'][:, 0, :3]).astype(np.float32))
            row['inside_boxes'] = {}
            for j, c in enumerate(dataset.class_names):
                b = s['gt_boxes'][s['gt_boxes'][:, 7] == j + 1, :7].astype(np.float32)
                if len(b) == 0:
                    continue
                inside = points_in_boxes_cpu(xyz, torch.from_numpy(b)).numpy().any(0) & (lab != IGNORE)
                ok = np.isin(lab, [names.index(x) for x in BOX_CLASSES.get(c, ())])
                row['inside_boxes'][c] = {'labelled_voxels': int(inside.sum()), 'matching': int((inside & ok).sum()),
                                          'matching_outside': int((~inside & ok).sum())}
        if 'occ_queries' in s:
            row['occ'] = occ_dump(s, dataset.class_names)
        rows.append(row)
    np.random.set_state(state)
    return rows


def occ_dump(s, class_names):
    """The occupancy targets of one augmented sample against its cloud and boxes. A LiDAR point lies in an occupied
    voxel, so a FREE centre has none within 0.09 m (half a voxel, less the smallest world scale and a resized box);
    a teacher turned or shifted against its cloud breaks that at once."""
    from scipy.spatial import cKDTree

    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from .occ_shape import FREE, FREE_NEAR, OCCUPIED
    q, state = s['occ_queries'][:, :3], s['occ_queries'][:, 3]
    out = {n: int((state == c).sum()) for n, c in (('free', FREE), ('free_near', FREE_NEAR), ('occupied', OCCUPIED))}
    if not len(q):
        return out
    d = cKDTree(s['points'][:, :3]).query(q, distance_upper_bound=0.25)[0]
    out['free_near_touching_a_point'] = float((d[state == FREE_NEAR] < 0.09).mean())
    out['occupied_seen_by_this_scan'] = float((d[state == OCCUPIED] < 0.18).mean())
    out['occupied_inside_boxes'] = {}
    for j, c in enumerate(class_names):
        b = s['gt_boxes'][s['gt_boxes'][:, 7] == j + 1, :7].astype(np.float32)
        if len(b):
            m = points_in_boxes_cpu(torch.from_numpy(np.ascontiguousarray(q)), torch.from_numpy(b)).numpy().any(0)
            out['occupied_inside_boxes'][c] = int((m & (state == OCCUPIED)).sum())
    return out


def seg_metrics(dataset):
    """mIoU of the last evaluation pass, summed over the ranks (rank-disjoint frames are the caller's duty)."""
    from ..engine import metrics_from_matrix
    out, mats = {}, {}
    for k, cm in dataset.seg_matrix.items():
        t = torch.as_tensor(cm.mat, dtype=torch.int64, device='cuda' if torch.cuda.is_available() else 'cpu')
        mats[k] = all_reduce_sum(t).cpu().numpy()
        out.update(metrics_from_matrix(mats[k], dataset.class_map.names, 'seg_' + k))
    t = torch.as_tensor([dataset.seg_points_without_voxel], device='cuda' if torch.cuda.is_available() else 'cpu')
    out['seg_points_without_voxel'] = int(all_reduce_sum(t))
    return out, mats


def save_checkpoint(path, model, optimizer, epoch, it):
    """ST3D's checkpoint keys, so load_params_from_file / load_params_with_optimizer and the AdaBN tools read it."""
    core = model.module if hasattr(model, 'module') else model
    state = {'epoch': epoch, 'it': it, 'model_state': {k: v.cpu() for k, v in core.state_dict().items()},
             'optimizer_state': optimizer.state_dict(), 'version': 'pcseg.multitask'}
    tmp = str(path) + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)
