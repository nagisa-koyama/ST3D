"""Seconds to load one accumulated training sample (the dataset's __getitem__: sweeps, motion compensation, augmentation,
voxelization with the cap lifted), by depth, on CPU (T05 §5 item 138 (g); ANALYSIS, source labels only).

The GPU probe (voxel_memory_probe.py, 41340) showed that GPU memory does not bind and that the GPU step barely grows with
depth (0.35 s at Boston 22, 0.40 s at 60, 0.50 s at 100 for 3 samples); its 20 steps sit inside the loader's prefetch, so
they cannot say how loader-bound a deeper row is. This times __getitem__ directly, single process, on a fixed random draw
of frames, so that a row's hours can be estimated as steps x max(GPU step, 3 x load / workers).

Usage (inside the container, from ST3D/tools):
  python analysis/accum_load_timing.py --cfg_file <cfg> --block NUSCENES_N008 --depths 22 45 60 --frames 30 --out <json>
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TOOLS_DIR)
sys.path.insert(0, os.path.join(_TOOLS_DIR, '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--block', required=True)
    ap.add_argument('--depths', type=int, nargs='+', required=True)
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import copy
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    import voxel_memory_probe as vmp

    cfg_from_yaml_file(a.cfg_file, cfg)
    logger = common_utils.create_logger()
    res = {'cfg_file': a.cfg_file, 'block': a.block, 'frames': a.frames, 'depths': {}}
    for n in a.depths:
        block = copy.deepcopy(vmp.select_block(cfg, a.block))
        vmp.set_depth_and_lift_cap(block, n)
        ds, _, _ = build_dataloader(dataset_cfg=block, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                    logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY', None))
        idx = np.random.RandomState(a.seed).choice(len(ds), a.frames, replace=False)
        ds[int(idx[0])]                                   # warm the first file handles; not timed
        np.random.seed(a.seed)
        t, vox = [], []
        for i in idx[1:]:
            t0 = time.perf_counter()
            d = ds[int(i)]
            t.append(time.perf_counter() - t0)
            vox.append(int(d['voxels'].shape[0]) if 'voxels' in d else None)
        res['depths'][n] = {'load_s_median': float(np.median(t)), 'load_s_mean': float(np.mean(t)),
                            'load_s_p90': float(np.percentile(t, 90)), 'voxels_median': float(np.median(vox)),
                            'frames_timed': len(t)}
        print('RESULT %s %s N=%d load s/sample median %.2f mean %.2f p90 %.2f voxels median %d' % (
            os.path.basename(a.cfg_file), a.block, n, np.median(t), np.mean(t), np.percentile(t, 90), np.median(vox)),
            flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
