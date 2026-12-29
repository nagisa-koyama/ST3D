"""Item 165 (experiments_md T05 §5 item 165): CPU checks of IA-SSD's single-sweep-density control (N->K) before a GPU row.
ANALYSIS, no label beyond the source loader's. From ST3D/tools inside the container, as a Slurm CPU job:

    python3 analysis/item165_checks.py identity <block> [--frames 40] [--calib_frames 100] --out <json>
        the control at its identity setting (count reference = its own accumulated cloud, unthinned): the two histograms are equal,
        the keep probability is 1 in every bin, and the points and boxes ENTERING the budget step equal the unthinned config's on
        the same frames under the same seeds. (The steps after the budget draw random numbers, so they cannot be compared: the
        thinning consumes draws even at probability 1.)
    python3 analysis/item165_checks.py counts <block> [--frames 300] [--calib_frames 1000] --out <json>
        the control calibrated as train.py calibrates it, against the single-sweep reference on the same frames: points entering
        the budget step per 5-m bin, inside POINT_CLOUD_RANGE (the gate: 0.90-1.10 in every 0-70-m bin holding >= 1 % of the
        reference's points, item 143's band) and in the x, y range only (what IA-SSD takes; reported); frames above the budget and
        copies per point on both sides; positive boxes the thinning and the budget empty, per class.
Exit 1 on a failure. The reference block against A1's loader is `item143_eq_checks.py refcheck`; the targets on copies are
`iassd_padding_check.py --block`. Tests: tests/test_item165_configs.py.
"""
import argparse
import json
import logging
import os
import random
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, 'analysis'))
D = 'cfgs/da-ieee-access-analysis/item165/iassd-item165-'
EQ, PLAIN = D + 'eq-nuscenes2kitti.yaml', D + 'accplain-nuscenes2kitti.yaml'
REF, IDN = D + '1sweep-reference.yaml', D + 'eq-identity-nuscenes2kitti.yaml'
EDGES = np.arange(0.0, 80.0, 5.0)


def same_entry(a, b):
    """The keys (points, gt_boxes) that differ between two clouds entering the budget step."""
    from item143_eq_checks import arrays_equal
    return [k for k in ('points', 'gt_boxes') if not arrays_equal(a[k], b[k])]


def count_verdict(eq, ref):
    from item143_eq_checks import gate_reading
    return gate_reading(eq, ref, EDGES)


def emptied(classes, before, after, n_classes):
    """{class: (positive boxes holding a point before, those holding none after)}."""
    out = {}
    for c in range(1, n_classes + 1):
        held = (classes == c) & (before > 0)
        out[c] = (int(held.sum()), int((held & (after == 0)).sum()))
    return out


def hook(ds):
    """Record the cloud and boxes entering each of the thinning and the budget step, and leaving the budget step."""
    rec, q = {}, ds.data_processor.data_processor_queue
    names = [getattr(getattr(f, 'func', None), '__name__', '') for f in q]
    assert names.count('sample_points') == 1, names

    def wrap(f, name):
        def g(data_dict=None):
            if name == 'sample_points_hist_based':
                rec['raw'] = data_dict['points'][:, :3].copy()
            if name == 'sample_points':
                rec['points'], rec['gt_boxes'] = data_dict['points'].copy(), np.asarray(data_dict['gt_boxes']).copy()
            out = f(data_dict=data_dict)
            if name == 'sample_points':
                rec['budgeted'] = out['points'][:, :3].copy()
            return out
        return g
    ds.data_processor.data_processor_queue = [wrap(f, n) for f, n in zip(q, names)]
    return rec


def build(cfg_path, block, logger, calib_frames=None):
    """(dataset, block config); a calibrated block gets its calibration exactly as train.py installs it."""
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    import item143_eq_checks as E
    cfg = cfg_from_yaml_file(cfg_path, EasyDict())
    ds, hists = E.build(cfg, block, logger), None
    if calib_frames:
        cfg.DATA_CONFIGS[block].HIST_DIST_FRAMES = calib_frames
        hists = E.calibrate(cfg, block, ds, logger)
    return ds, cfg, hists


def get(ds, rec, i):
    np.random.seed(1000 + i); random.seed(1000 + i)
    rec.clear()
    ds[i]
    return dict(rec)


def identity(a, logger):
    from item143_eq_checks import frame_infos, seed_inside_getitem, strided
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    seed_inside_getitem(NuScenesDataset)            # both histograms draw alike, so they must be equal
    ds, _, (src, tgt, rate, _) = build(IDN, a.block, logger, a.calib_frames)
    pl, _, _ = build(PLAIN, a.block, logger)
    r1, r2, bad = hook(ds), hook(pl), []
    frames = strided(len(ds), a.frames)
    for i in frames:
        assert frame_infos(ds)[i]['lidar_path'] == frame_infos(pl)[i]['lidar_path']
        k = same_entry(get(ds, r1, i), get(pl, r2, i))
        if k:
            bad.append((i, k))
    res = dict(check='identity', block=a.block, frames=len(frames), hist_equal=bool(np.array_equal(src, tgt)),
               rate_min=float(rate.min()), rate_max=float(rate.max()), mismatched=bad)
    res['passed'] = bool(res['hist_equal'] and rate.min() == 1.0 == rate.max() and not bad and len(frames) > 0)
    return res


def counts(a, logger):
    from arm_point_count_bins import bin_counts, in_voxel_range
    from item143_eq_checks import calibration_check, frame_infos, strided
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    np.random.seed(666); random.seed(666)
    eq, cfg, (src, tgt, rate, _) = build(EQ, a.block, logger, a.calib_frames)
    ref, _, _ = build(REF, a.block, logger)
    rng, budget = cfg.DATA_CONFIGS[a.block].POINT_CLOUD_RANGE, 28672
    side, tot = {}, {c: [0, 0, 0] for c in range(1, len(cfg.CLASS_NAMES) + 1)}

    def in_box(pts, b):
        return roiaware_pool3d_utils.points_in_boxes_cpu(np.ascontiguousarray(pts, dtype=np.float32),
                                                         np.ascontiguousarray(b[:, :7], dtype=np.float32)).sum(1)
    frames = strided(len(eq), a.frames)
    for name, ds in (('eq', eq), ('ref', ref)):
        rec, grid, xy, n = hook(ds), [], [], []
        for i in frames:
            assert frame_infos(eq)[i]['lidar_path'] == frame_infos(ref)[i]['lidar_path']
            r = get(ds, rec, i)
            p = r['points'][:, :3]
            grid.append(bin_counts(in_voxel_range(p, rng)[:, :2])); xy.append(bin_counts(p[:, :2])); n.append(len(p))
            b = r['gt_boxes']
            b = b[b[:, 7] > 0] if len(b) else b
            if name == 'eq' and len(b):
                before, thin, last = in_box(r['raw'], b), in_box(p, b), in_box(r['budgeted'], b)
                for c, (held, gone) in emptied(b[:, 7], before, thin, len(tot)).items():
                    tot[c][0] += held; tot[c][1] += gone
                for c, (_, gone) in emptied(b[:, 7], before, last, len(tot)).items():
                    tot[c][2] += gone
        n = np.asarray(n)
        side[name] = dict(in_grid=np.mean(grid, 0).tolist(), in_xy=np.mean(xy, 0).tolist(), entering_median=float(np.median(n)),
                          entering_mean=float(n.mean()), entering_p10_p90=[float(x) for x in np.percentile(n, (10, 90))],
                          frames_above_budget=float((n > budget).mean()),
                          copies_median=float(np.median(budget / np.minimum(n, budget))))
    res = dict(check='counts', block=a.block, frames=len(frames), calib_frames=a.calib_frames,
               calibration=calibration_check(src, tgt, rate), src_per_frame=float(src.sum()), ref_per_frame=float(tgt.sum()),
               rate=[float(rate.min()), float(rate.max())], gate=count_verdict(side['eq']['in_grid'], side['ref']['in_grid']),
               in_xy=count_verdict(side['eq']['in_xy'], side['ref']['in_xy']), sides=side,
               boxes={cfg.CLASS_NAMES[c - 1]: dict(held_before=v[0], emptied_by_thinning=v[1], emptied_after_budget=v[2])
                      for c, v in tot.items()})
    res['passed'] = bool(res['calibration']['passed'] and res['gate']['passed'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('check', choices=['identity', 'counts'])
    ap.add_argument('block', choices=['NUSCENES_N008', 'NUSCENES_N015'])
    ap.add_argument('--frames', type=int, default=None)
    ap.add_argument('--calib_frames', type=int, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.frames = a.frames or {'identity': 40, 'counts': 300}[a.check]
    a.calib_frames = a.calib_frames or {'identity': 100, 'counts': 1000}[a.check]
    os.chdir(TOOLS)
    import _init_path  # noqa: F401
    logger = logging.getLogger('item165'); logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.WARNING)
    res = {'identity': identity, 'counts': counts}[a.check](a, logger)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    print('%s %s: %s' % (a.check, a.block, 'PASS' if res['passed'] else 'FAIL'))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
