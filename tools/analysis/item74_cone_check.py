"""Item 74b's real-data check of NORM_STATS_CONE (experiments_md 20261003_05 §5 item 74b; user decision 2026-11-29 ~11:10 JST:
flash frames take the dense normalization statistics inside the scoring cone). It must pass before any GPU row uses the key.
CPU only, labels unused.

    python3 analysis/item74_cone_check.py [--frames 40] [--out /home/koyama/data/item74/cone_check] [--disable a,b] [--radius R] [--pair_tol T]

On flash, from P_f->P_s's source config (centerpoint-pandaset-flash2spin-115ep.yaml, whose augmentor flips along x and y,
rotates by up to 45 deg and scales):
1. identity: with and without NORM_STATS_CONE at the same numpy seed, each training frame's points and voxels are bitwise equal
   (the probe leaves nothing behind and draws no random number);
2. tracking, paired (gate revised 2026-11-29 11:52 JST after job 37542 failed the first gate, see below): in every augmented
   training frame the share of points in the cone that `norm_cone` reports (the point test of extract_fov_gt) is within 0.01
   of the same frame's share loaded without augmentation (heading EVAL_FOV_HEADING), and at most 0.02 of the points lie in the
   opposite cone (heading + 180), which a missed flip would fill;
3. evaluation frames (flash val, no augmentation) report heading EVAL_FOV_HEADING exactly.
The first gate (>= 99 % of the points in the tracked cone, every frame) failed in 37542 on 12 of 40 training frames AND on 9
of 40 unaugmented val frames (min 0.958 in both), where no tracking is involved: some flash frames hold up to 4 % of their
points outside the 60 deg scoring cone about the origin, so the gate tested the data, not the tracking.
The rerun 37543 failed on 1 of 40 training frames (frame 1501: 0.9691 tracked against 0.9562 unaugmented, |diff| 0.0129 >
0.01), with 0.0 of any frame's points in the opposite cone. The flash augmentor has no gt_sampling (active: object scaling,
world flip, rotation, scaling), so a higher share after augmentation points at the crop: the square POINT_CLOUD_RANGE keeps a
different set of far points (75.2-106 m) once the frame is rotated, and world scaling moves points across it and the z cut.
Diagnosis (fixed 2026-11-29 ~14:55 JST, before it ran; T05 item 74b): `--disable random_world_scaling,random_object_scaling
--radius 75.2 --pair_tol 0.001`. With only flip and rotation left (the two operations that move the cone axis; scaling moves no
angle) and the shares taken over points within 75.2 m of the origin (inside the square at any rotation, so neither frame's crop
removes them), the tracked and unaugmented shares are of the same points and must agree to 0.001 on every frame (the rest of
the gate as above). Tracking is confirmed only if that passes.
Descriptive: the share of points in the masked cells of the two BEV map sizes (stride 8 and 4), augmented against the same
frames unaugmented (cell centres cut the cone's edge), and the spread of the tracked headings.
Tests of the pieces: tests/test_norm_swap_cone.py.
"""
import argparse
import contextlib
import copy
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
os.chdir(TOOLS)
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.models.model_utils.norm_swap import cone_mask  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

CFG = 'cfgs/da-ieee-access-b1/centerpoint-pandaset-flash2spin-115ep.yaml'
PAIR_TOL = 0.01
OPPOSITE_MAX = 0.02
logger = common_utils.create_logger()


def in_cone(xy, fov, heading):
    a = -math.radians(heading)
    xr = xy[:, 0] * math.cos(a) - xy[:, 1] * math.sin(a)
    yr = xy[:, 0] * math.sin(a) + xy[:, 1] * math.cos(a)
    return (np.abs(np.arctan2(yr, xr)) < math.radians(fov) / 2) & (xr > 0)


def near(xy, radius):
    return xy if radius is None else xy[np.hypot(xy[:, 0], xy[:, 1]) < radius]


def cell_share(xy, pcr, hw, fov, heading):
    h, w = hw
    m = cone_mask(h, w, pcr, fov, heading).numpy()
    j = np.clip(((xy[:, 0] - pcr[0]) / (pcr[3] - pcr[0]) * w).astype(int), 0, w - 1)
    i = np.clip(((xy[:, 1] - pcr[1]) / (pcr[4] - pcr[1]) * h).astype(int), 0, h - 1)
    return float(m[i, j].mean())


def build(dcfg, class_names, training):
    with contextlib.redirect_stdout(io.StringIO()):
        ds, _, _ = build_dataloader(dataset_cfg=dcfg, class_names=class_names, batch_size=1, dist=False, workers=0,
                                    logger=logger, training=training)
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--out', default='/home/koyama/data/item74/cone_check')
    ap.add_argument('--disable', default='', help='comma-separated augmentations added to DISABLE_AUG_LIST (diagnosis)')
    ap.add_argument('--radius', type=float, default=None, help='shares over points within this xy radius only (diagnosis)')
    ap.add_argument('--pair_tol', type=float, default=PAIR_TOL)
    args = ap.parse_args()
    disabled = [a for a in args.disable.split(',') if a]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = cfg_from_yaml_file(CFG, EasyDict())
    if disabled:
        aug = cfg.DATA_CONFIG.DATA_AUGMENTOR
        names = [a['NAME'] for a in aug.AUG_CONFIG_LIST]
        assert all(d in names for d in disabled), (disabled, names)
        aug.DISABLE_AUG_LIST = list(aug.get('DISABLE_AUG_LIST', None) or []) + disabled
    plain_cfg = copy.deepcopy(cfg.DATA_CONFIG)
    cone_cfg = copy.deepcopy(cfg.DATA_CONFIG); cone_cfg.NORM_STATS_CONE = True
    fov, heading0 = float(cone_cfg.EVAL_FOV_DEGREE), float(cone_cfg.get('EVAL_FOV_HEADING', 0.0))
    ds_plain = build(plain_cfg, cfg.CLASS_NAMES, True)
    ds_cone = build(cone_cfg, cfg.CLASS_NAMES, True)
    ds_eval = build(cone_cfg, cfg.CLASS_NAMES, False)
    ds_noaug = build(cone_cfg, cfg.CLASS_NAMES, True)
    ds_noaug.data_augmentor.data_augmentor_queue = []
    pcr = [float(v) for v in ds_cone.point_cloud_range]
    gx, gy = int(ds_cone.grid_size[0]), int(ds_cone.grid_size[1])
    maps = [(gy // 8, gx // 8), (gy // 4, gx // 4)]
    fails, rows = [], []
    idx = np.linspace(0, len(ds_cone) - 1, args.frames).astype(int)
    for k, i in enumerate(idx):
        np.random.seed(1000 + k); d1 = ds_cone[int(i)]
        np.random.seed(1000 + k); d0 = ds_plain[int(i)]
        same = (np.array_equal(d1['points'], d0['points']) and np.array_equal(d1['voxels'], d0['voxels'])
                and np.array_equal(d1['voxel_coords'], d0['voxel_coords']))
        if not same:
            fails.append(f'train frame {i}: points / voxels differ with the key')
        if 'norm_cone' in d0 or 'norm_cone' not in d1:
            fails.append(f'train frame {i}: norm_cone present without the key, or missing with it')
            continue
        f, h = float(d1['norm_cone'][0]), float(d1['norm_cone'][1])
        if abs(f - fov) > 1e-4 or not np.allclose(d1['norm_cone'][2:], pcr, atol=1e-4):
            fails.append(f'train frame {i}: norm_cone {d1["norm_cone"].tolist()}')
        xy = near(d1['points'][:, :2], args.radius)
        share = float(in_cone(xy, fov, h).mean())
        opposite = float(in_cone(xy, fov, h + 180.0).mean())
        np.random.seed(1000 + k); dn = ds_noaug[int(i)]
        hn = float(dn['norm_cone'][1])
        share_unaug = float(in_cone(near(dn['points'][:, :2], args.radius), fov, hn).mean())
        if abs(hn - heading0) > 1e-6:
            fails.append(f'train frame {i} without augmentation: heading {hn}')
        if abs(share - share_unaug) > args.pair_tol:
            fails.append(f'train frame {i}: {share:.4f} in the tracked cone (heading {h:.1f}) against {share_unaug:.4f} '
                         f'unaugmented')
        if opposite > OPPOSITE_MAX:
            fails.append(f'train frame {i}: {opposite:.4f} of the points in the opposite cone (heading {h:.1f})')
        rows.append(dict(split='train', index=int(i), heading=h, points=int(len(xy)), point_share=share,
                         point_share_unaugmented=share_unaug, point_share_opposite=opposite,
                         cell_share=[cell_share(xy, pcr, hw, fov, h) for hw in maps]))
    for k, i in enumerate(np.linspace(0, len(ds_eval) - 1, args.frames).astype(int)):
        d = ds_eval[int(i)]
        h = float(d['norm_cone'][1])
        xy = near(d['points'][:, :2], args.radius)
        share = float(in_cone(xy, fov, h).mean())
        if abs(h - heading0) > 1e-6:
            fails.append(f'val frame {i}: heading {h} instead of {heading0}')
        rows.append(dict(split='val', index=int(i), heading=h, points=int(len(xy)), point_share=share,
                         cell_share=[cell_share(xy, pcr, hw, fov, h) for hw in maps]))
    tr = [r for r in rows if r['split'] == 'train']; va = [r for r in rows if r['split'] == 'val']
    hs = np.array([r['heading'] for r in tr])
    summary = dict(config=CFG, disabled=disabled, radius=args.radius, pair_tol=args.pair_tol, fov=fov, heading0=heading0, maps=maps, frames=args.frames, fails=fails,
                   train_point_share_min=min(r['point_share'] for r in tr), val_point_share_min=min(r['point_share'] for r in va),
                   train_pair_diff_max=max(abs(r['point_share'] - r['point_share_unaugmented']) for r in tr),
                   train_opposite_max=max(r['point_share_opposite'] for r in tr),
                   train_cell_share_mean=[float(np.mean([r['cell_share'][m] for r in tr])) for m in range(2)],
                   val_cell_share_mean=[float(np.mean([r['cell_share'][m] for r in va])) for m in range(2)],
                   heading_backward=int((np.abs(hs) > 90).sum()), heading_std=float(hs.std()),
                   heading_range=[float(hs.min()), float(hs.max())])
    (out / 'cone_check.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=1))
    print('PASSED' if not fails else 'FAILED (%d)' % len(fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
