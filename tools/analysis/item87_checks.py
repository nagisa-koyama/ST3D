"""Item 87's checks before any GPU row (experiments_md 20261003_05 §5 item 87; bug_prevention_checklist rules 4 and 8).
CPU; a Slurm CPU job from ST3D/tools inside the container (PandaSet is not read, so no /root/ST3D bind is needed).

    python analysis/item87_checks.py [--frames 40]

  1. LOADERS (rule 8): for each nuScenes platform (training mode, augmentation ON, each frame seeded alike) and for the
     KITTI target (evaluation mode), the with-intensity config gives exactly the x, y, z of 27468's config, in the same
     order, and the same labelled boxes; its fourth column is intensity in [0, 1] and not constant.
  2. EVAL TWINS: -calrings / -calglobal resolve to the training config with one processor step,
     map_intensity_to_reference, inserted before voxelisation in DATA_CONFIG_TAR, and nothing else; the tables exist
     (host path) and map every value into [0, 1].
Any failed check raises (exit 1). The config diff against 27468's logged config is analysis/rr_config_diff.py.
"""
import argparse
import contextlib
import copy
import io
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: E402,F401

BASE = 'cfgs/da-ieee-access/centerpoint-accum-legaldepth-nuscenes2kitti.yaml'
XI = 'cfgs/da-ieee-access-intensity/centerpoint-xi-accum-legaldepth-nuscenes2kitti.yaml'
TWINS = {v: 'cfgs/da-ieee-access-intensity/centerpoint-xi-accum-legaldepth-nuscenes2kitti-cal%s.yaml' % v
         for v in ('rings', 'global')}
TABLE = '/home/koyama/data/intensity_tables/accum_legaldepth_nuscenes2kitti_%s.npz'
FAILS = []


def check(ok, msg):
    print('    [%s] %s' % ('ok' if ok else 'FAIL', msg), flush=True)
    if not ok:
        FAILS.append(msg)


def load(path):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def build(cfg, dcfg, training, logger):
    from pcdet.datasets import build_dataloader
    with contextlib.redirect_stdout(io.StringIO()):
        ds, _, _ = build_dataloader(dataset_cfg=dcfg, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                    logger=logger, training=training, model_ontology=cfg.get('ONTOLOGY'))
    return ds


def strided(n, k):
    return np.unique(np.linspace(0, n - 1, k).astype(int))


def same_frames(name, ds_x, ds_i, frames):
    n_pts, ints = 0, []
    for i in strided(len(ds_x), frames):
        np.random.seed(int(i)); a = ds_x[int(i)]
        np.random.seed(int(i)); b = ds_i[int(i)]
        pa, pb = a['points'], b['points']
        if pa.shape[0] != pb.shape[0] or not np.array_equal(pa[:, :3], pb[:, :3]):
            check(False, '%s frame %d: x, y, z differ (%d against %d points)' % (name, i, pa.shape[0], pb.shape[0]))
            return
        ga, gb = a.get('gt_boxes', np.zeros((0, 8))), b.get('gt_boxes', np.zeros((0, 8)))
        if not np.array_equal(ga, gb):
            check(False, '%s frame %d: labelled boxes differ' % (name, i))
            return
        if pb.shape[1] != pa.shape[1] + 1:
            check(False, '%s frame %d: %d columns against %d' % (name, i, pb.shape[1], pa.shape[1]))
            return
        ints.append(pb[:, 3]); n_pts += pa.shape[0]
    v = np.concatenate(ints)
    check(True, '%s: %d frames, %d points, x, y, z, order and boxes identical' % (name, frames, n_pts))
    check(v.min() >= 0 and v.max() <= 1 and v.std() > 0, '%s: intensity in [%.3f, %.3f], std %.3f' % (
        name, v.min(), v.max(), v.std()))


def loaders(frames, logger):
    cx, ci = load(BASE), load(XI)
    print('== 1. loaders, %d frames each' % frames, flush=True)
    for name in cx.DATA_CONFIGS:
        same_frames('nuScenes %s (train, augmentation on)' % name, build(cx, cx.DATA_CONFIGS[name], True, logger),
                    build(ci, ci.DATA_CONFIGS[name], True, logger), frames)
    same_frames('KITTI target (eval)', build(cx, cx.DATA_CONFIG_TAR, False, logger),
                build(ci, ci.DATA_CONFIG_TAR, False, logger), frames)


def twins():
    ci = load(XI)
    print('== 2. eval twins', flush=True)
    for v, path in TWINS.items():
        ct = load(path)
        a, b = copy.deepcopy(ci), copy.deepcopy(ct)
        pa, pb = a.DATA_CONFIG_TAR.pop('DATA_PROCESSOR'), b.DATA_CONFIG_TAR.pop('DATA_PROCESSOR')
        for k in ('TAG', 'EXP_GROUP_PATH', '_BASE_CONFIG_'):
            a.pop(k, None); b.pop(k, None)
        check(a == b, '%s: everything outside DATA_CONFIG_TAR.DATA_PROCESSOR equals the training config' % v)
        names = [p['NAME'] for p in pb]
        k = names.index('map_intensity_to_reference') if 'map_intensity_to_reference' in names else -1
        rest = [p for j, p in enumerate(pb) if j != k]
        check(k >= 0 and names[k + 1] == 'transform_points_to_voxels' and rest == list(pa),
              '%s: one map step inserted before voxelisation, the other steps equal' % v)
        tab = pb[k]['TABLES'] if k >= 0 else ''
        host = tab.replace('/storage/', '/home/koyama/data/')
        check(host == TABLE % v and os.path.exists(host), '%s: table %s exists' % (v, host))
        if os.path.exists(host):
            t = np.load(host)
            check(np.all((t['to_q'] >= 0) & (t['to_q'] <= 1)), '%s: every mapped quantile in [0, 1]' % v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=40)
    a = ap.parse_args()
    os.chdir(TOOLS)
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    twins()
    loaders(a.frames, logger)
    print('\n%d check(s) failed' % len(FAILS) if FAILS else '\nall checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
