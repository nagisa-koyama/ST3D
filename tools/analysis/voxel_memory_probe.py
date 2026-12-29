"""Peak GPU memory and seconds per training step against occupied voxels, for an accumulation config at a given depth
with the voxel cap lifted (T05 §5 item 138 (g); ANALYSIS, source labels only, no target).

User principle, 2026-12-20: 「本来、上限は計算資源からくるべき」. This measures the resource: one training step of the
method's detector (model_fn_decorator, optimizer, grad clip, as profile_throughput.py) on real accumulated source clouds,
with MAX_SWEEPS set to the depth under test and MAX_NUMBER_OF_VOXELS (train) lifted so that no voxel is dropped. Per step
it records the occupied voxels of every sample in the batch, the step's peak allocated / reserved GPU memory, the time
spent waiting for the loader and the GPU time. One depth per process (profile_throughput.py's lesson: a fresh process
per combination; tools/scripts/_voxel_probe_20261220.sh drives it).

Usage (inside the container, from ST3D/tools):
  python analysis/voxel_memory_probe.py --cfg_file <cfg> --block NUSCENES_N008 --max_sweeps 45 \
      --batch_size 3 --workers 4 --warmup 3 --measure 20 --out /home/koyama/data/voxel_probe/n008_45.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TOOLS_DIR)
sys.path.insert(0, os.path.join(_TOOLS_DIR, '..'))

LIFTED = 4000000


def select_block(cfg, block):
    """The source block to build: DATA_CONFIGS[block] for a multi-source config, else DATA_CONFIG."""
    if block == 'DATA_CONFIG':
        if 'DATA_CONFIG' not in cfg:
            raise SystemExit('no DATA_CONFIG in this config')
        return cfg.DATA_CONFIG
    if 'DATA_CONFIGS' not in cfg or block not in cfg.DATA_CONFIGS:
        raise SystemExit('no DATA_CONFIGS.%s in this config' % block)
    return cfg.DATA_CONFIGS[block]


def set_depth_and_lift_cap(block_cfg, max_sweeps, lifted=LIFTED):
    """Set MAX_SWEEPS and lift the training voxel cap of the block's voxelization step. Returns the old values."""
    old_sweeps = block_cfg.get('MAX_SWEEPS')
    block_cfg.MAX_SWEEPS = max_sweeps
    old_cap = None
    hits = 0
    for proc in block_cfg.DATA_PROCESSOR:
        if proc.NAME == 'transform_points_to_voxels':
            old_cap = dict(proc.MAX_NUMBER_OF_VOXELS)
            proc.MAX_NUMBER_OF_VOXELS = {'train': lifted, 'test': max(lifted, old_cap.get('test', 0))}
            hits += 1
    if hits != 1:
        raise SystemExit('expected one transform_points_to_voxels step, found %d' % hits)
    return old_sweeps, old_cap


def voxels_per_sample(batch, batch_size):
    b = np.asarray(batch['voxel_coords'][:, 0]).astype(int)
    return np.bincount(b, minlength=batch_size).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--block', required=True, help='NUSCENES_N008 / NUSCENES_N015 / DATA_CONFIG')
    ap.add_argument('--max_sweeps', type=int, required=True)
    ap.add_argument('--batch_size', type=int, default=3)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--measure', type=int, default=20)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, model_fn_decorator
    from pcdet.utils import common_utils
    from train_utils.optimization import build_optimizer

    cfg_from_yaml_file(a.cfg_file, cfg)
    block = select_block(cfg, a.block)
    old_sweeps, old_cap = set_depth_and_lift_cap(block, a.max_sweeps)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    logger = common_utils.create_logger()
    gpu = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    logger.info('probe %s %s: MAX_SWEEPS %s -> %d, train voxel cap %s -> %d, GPU %s (%.1f GB)', a.cfg_file, a.block,
                old_sweeps, a.max_sweeps, old_cap, LIFTED, gpu, total_gb)

    dataset, _, _ = build_dataloader(dataset_cfg=block, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                     workers=0, logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.cuda()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    model_func = model_fn_decorator()
    g = torch.Generator()
    g.manual_seed(a.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, pin_memory=True, num_workers=a.workers,
                                         shuffle=True, generator=g, collate_fn=dataset.collate_batch, drop_last=True,
                                         timeout=0, persistent_workers=a.workers > 0)
    steps, status = [], 'ok'
    it = iter(loader)
    try:
        for step in range(a.warmup + a.measure):
            t0 = time.perf_counter()
            batch = next(it)
            t1 = time.perf_counter()
            vox = voxels_per_sample(batch, a.batch_size)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            loss = model_func(model, batch)[0]
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
            optimizer.step()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            rec = {'step': step, 'warmup': step < a.warmup, 'voxels': vox, 'voxels_sum': int(sum(vox)),
                   'points': int(batch['points'].shape[0]), 'peak_alloc_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
                   'peak_reserved_gb': torch.cuda.max_memory_reserved() / 2 ** 30, 'data_s': t1 - t0,
                   'gpu_s': t2 - t1, 'loss': float(loss.detach())}
            steps.append(rec)
            logger.info('step %2d voxels %s peak %.2f / %.2f GB data %.2f s gpu %.2f s', step, vox,
                        rec['peak_alloc_gb'], rec['peak_reserved_gb'], rec['data_s'], rec['gpu_s'])
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if isinstance(e, RuntimeError) and 'out of memory' not in str(e).lower():
            raise
        status = 'OOM at step %d (voxels %s)' % (len(steps), vox)
        logger.info(status)
    m = [s for s in steps if not s['warmup']]
    summary = {
        'cfg_file': a.cfg_file, 'block': a.block, 'max_sweeps': a.max_sweeps, 'trained_max_sweeps': old_sweeps,
        'trained_voxel_cap': old_cap, 'batch_size': a.batch_size, 'workers': a.workers, 'gpu': gpu,
        'gpu_total_gb': total_gb, 'status': status, 'measured_steps': len(m),
        'voxels_per_sample_max': max((max(s['voxels']) for s in m), default=None),
        'voxels_per_sample_median': float(np.median([v for s in m for v in s['voxels']])) if m else None,
        'peak_reserved_gb_max': max((s['peak_reserved_gb'] for s in m), default=None),
        'peak_alloc_gb_max': max((s['peak_alloc_gb'] for s in m), default=None),
        'data_s_median': float(np.median([s['data_s'] for s in m])) if m else None,
        'gpu_s_median': float(np.median([s['gpu_s'] for s in m])) if m else None,
        'steps': steps,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(summary, open(a.out, 'w'), indent=1)
    print('RESULT %s %s N=%d status=%s vox/sample max %s median %s peak reserved %.2f GB data %.2f s gpu %.2f s' % (
        os.path.basename(a.cfg_file), a.block, a.max_sweeps, status, summary['voxels_per_sample_max'],
        summary['voxels_per_sample_median'], summary['peak_reserved_gb_max'] or -1, summary['data_s_median'] or -1,
        summary['gpu_s_median'] or -1))


if __name__ == '__main__':
    main()
