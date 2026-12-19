"""Loader checks of experiments_md 20261003_05 §5 item 133 M (design fixed 2026-12-18 13:10 JST), before any Waymo or PandaSet-64 M
row (bug-prevention rules 8 and 9): the evaluation-only keys EVAL_FACTOR_SWAP.RANGE_KEEP (Waymo, PandaSet) and
RING_FOV_CUT.APPLY_AT_EVAL (PandaSet) on real frames, against the target oracle's DATA_CONFIG_TAR (the block every M row's eval
config reads), N strided val frames, `points` after the full __getitem__:
  1. identity: RANGE_KEEP at rate 1 gives exactly the base block's points on every frame;
  2. determinism: the same frame read twice with h^eq's rates gives the same points;
  3. kept share: with h^eq's rates (item 133 V), kept / base over the frames within 0.01 of the rate-weighted expectation
     (each base point weighted by the rate of its 1.5-m horizontal-radius bin; beyond 75 m the last rate);
  4. training mode untouched: a TRAINING-mode dataset with the keys set gives the training points of the block without the
     evaluation-only keys (augmentation off, the same np.random seed per frame; the training keys LIDAR_INDICES / RING_FOV_CUT
     stay on both sides);
  5. (PandaSet) RING_FOV_CUT.APPLY_AT_EVAL keeps exactly the base points whose channel lies in the cut (the training rows'
     mask, pandaset_rings.channels_in_fov over the cached labels), in order;
  6. (Waymo) the twin's LIDAR_INDICES [0] block with rate 1 equals LIDAR_INDICES [0] alone (identity under the TOP cut).
Exit 1 if any check fails. CPU only, as a Slurm CPU job:

    python3 analysis/item133_loader_check.py --part W --frames 40 --out /home/koyama/data/item133/M/loader_check_W.json
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / 'analysis'))


def build(block, cfg, training, logger):
    from pcdet.datasets import __all__ as DATASETS
    ontology = cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None)
    ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=cfg.CLASS_NAMES, root_path=None, training=training,
                                 logger=logger, model_ontology=ontology)
    if training:
        from item133_aug import augmentation_off   # a bare _augmentation_off(ds) did nothing (item133_aug.py)
        augmentation_off(ds)
    return ds


def pts(ds, i, seed=None):
    if seed is not None:
        np.random.seed(seed)
    return np.asarray(ds[i]['points'])


def expected_share(base_points_list, rate, edges):
    rate, edges = np.asarray(rate), np.asarray(edges)
    w = n = 0.0
    for p in base_points_list:
        b = np.clip(np.searchsorted(edges, np.hypot(p[:, 0], p[:, 1]), side='right') - 1, 0, len(rate) - 1)
        w += rate[b].sum()
        n += len(p)
    return w / max(n, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--part', choices=['W', 'P'], required=True)
    p.add_argument('--frames', type=int, default=40)
    p.add_argument('--train_frames', type=int, default=10)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    import _init_path  # noqa: F401
    from easydict import EasyDict
    import item47_thin_check as t47
    import make_item133_configs as m133
    from pcdet.config import cfg_from_yaml_file
    from pcdet.utils import common_utils
    os.chdir(TOOLS)
    logger = common_utils.create_logger(rank=0)
    rate = m133.rates(args.part)
    assert rate is not None, 'item 133 V has not written the rates for part %s' % args.part
    cfg = cfg_from_yaml_file(t47.ORACLE[args.part], EasyDict())
    base = cfg.DATA_CONFIG_TAR
    assert base.get('EVAL_FACTOR_SWAP', None) is None and base.get('RING_FOV_CUT', None) is None

    def with_keys(rate_list, top=False, fov=False, rk=True):
        b = copy.deepcopy(base)
        if rk:
            b['EVAL_FACTOR_SWAP'] = EasyDict({'RANGE_KEEP': EasyDict({'EDGES': m133.EDGES, 'RATE': list(rate_list)})})
        if top:
            b['LIDAR_INDICES'] = [0]
        if fov:
            b['RING_FOV_CUT'] = EasyDict(dict(m133.pandaset_fov_cut(), APPLY_AT_EVAL=True))
        return b

    res, fail = {'part': args.part, 'frames': args.frames, 'rate': rate}, []
    ev_base = build(base, cfg, False, logger)
    idx = list(range(0, len(ev_base), max(1, len(ev_base) // args.frames)))[:args.frames]
    base_pts = [pts(ev_base, i) for i in idx]

    one = build(with_keys([1.0] * 50), cfg, False, logger)
    n_id = sum(int(np.array_equal(pts(one, i), b)) for i, b in zip(idx, base_pts))
    res['identity_frames_equal'] = n_id
    if n_id != len(idx):
        fail.append('1 identity: %d of %d frames equal' % (n_id, len(idx)))

    cut = build(with_keys(rate), cfg, False, logger)
    cut_pts = [pts(cut, i) for i in idx]
    n_det = sum(int(np.array_equal(pts(cut, i), c)) for i, c in zip(idx, cut_pts))
    res['deterministic_frames'] = n_det
    if n_det != len(idx):
        fail.append('2 determinism: %d of %d frames equal' % (n_det, len(idx)))
    kept = sum(len(c) for c in cut_pts) / max(1, sum(len(b) for b in base_pts))
    exp = expected_share(base_pts, rate, m133.EDGES)
    res.update(kept_share=kept, expected_share=exp)
    if abs(kept - exp) > 0.01:
        fail.append('3 kept share %.4f against %.4f' % (kept, exp))

    keys_all = with_keys(rate, top=args.part == 'W', fov=args.part == 'P')
    tr_base, tr_keys = build(base, cfg, True, logger), build(keys_all, cfg, True, logger)
    tidx = list(range(0, len(tr_base), max(1, len(tr_base) // args.train_frames)))[:args.train_frames]
    if args.part == 'W':   # LIDAR_INDICES is not an evaluation-only key: compare against a training block with it alone
        tr_base = build(with_keys(rate, top=True, rk=False), cfg, True, logger)
    else:                  # RING_FOV_CUT acts in training by design; only APPLY_AT_EVAL and EVAL_FACTOR_SWAP are evaluation keys
        b = copy.deepcopy(base)
        b['RING_FOV_CUT'] = EasyDict(m133.pandaset_fov_cut())
        tr_base = build(b, cfg, True, logger)
    n_tr = sum(int(np.array_equal(pts(tr_keys, i, seed=i), pts(tr_base, i, seed=i))) for i in tidx)
    res['training_frames_equal'] = n_tr
    if n_tr != len(tidx):
        fail.append('4 training mode: %d of %d frames equal' % (n_tr, len(tidx)))

    if args.part == 'P':
        from pcdet.datasets.pandaset.pandaset_rings import load_cached_labels, channels_in_fov
        from pcdet.utils.common_utils import mask_points_by_range
        fc = m133.pandaset_fov_cut()
        fov = build(with_keys(rate, fov=True, rk=False), cfg, False, logger)
        n_fov, share = 0, []
        for i, b in zip(idx, base_pts):
            info = ev_base.pandaset_infos[i]
            raw = ev_base._get_points_with_sweeps(info, ev_base._get_pose(info))
            labels = load_cached_labels(fc['LABEL_CACHE'], info['sequence'], info['frame_idx'], len(raw))
            m = np.isin(labels, channels_in_fov(fc['TARGET_FOV_DEG'], fc['SPACING_DEG']))
            want = raw[m]
            if ev_base.dataset_cfg.get('SHIFT_COOR', None):
                want[:, 0:3] += np.array(ev_base.dataset_cfg.SHIFT_COOR, dtype=np.float32)
            got = pts(fov, i)
            # the data processor's range mask (x, y) then decides which of them reach `points`: count and rows must agree
            want = want[mask_points_by_range(want, ev_base.point_cloud_range)]
            rows = lambda a: set(map(tuple, np.round(a[:, :3], 5).tolist()))  # noqa: E731  (x y z: the block may feed only these)
            n_fov += int(len(got) == len(want) and rows(got) == rows(want))
            share.append(len(got) / max(1, len(b)))
        res['fov_subset_frames'] = n_fov
        res['fov_kept_share_mean'] = float(np.mean(share))
        if n_fov != len(idx):
            fail.append('5 RING_FOV_CUT.APPLY_AT_EVAL: %d of %d frames are the channel cut' % (n_fov, len(idx)))
    else:
        top1 = build(with_keys([1.0] * 50, top=True), cfg, False, logger)
        top0 = build(with_keys(rate, top=True, rk=False), cfg, False, logger)
        n_top = sum(int(np.array_equal(pts(top1, i), pts(top0, i))) for i in idx[:10])
        res['top_identity_frames_equal'] = n_top
        if n_top != len(idx[:10]):
            fail.append('6 TOP identity: %d of %d frames equal' % (n_top, len(idx[:10])))
    res['failures'] = fail
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'rate'}, indent=1))
    sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
