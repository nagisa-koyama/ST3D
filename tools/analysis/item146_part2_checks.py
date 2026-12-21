"""Checks before item 146's part-2 rows reach a GPU (experiments_md 20261003_05 §5 item 146; bug-prevention checklist
rules 4 and 8). CPU, ANALYSIS. Run from tools/ as a Slurm CPU job, inside the container.

    python analysis/item146_part2_checks.py identity <lattice cfg> <n> <out.json>
        RING_PATTERN.ELEVATIONS_DEG at its identity setting on n strided Waymo TRAIN frames (rule 8: n >= 40): the
        lattice row's training dataset with RING_PATTERN {SPACING_DEG 1.33, AZ_RES_DEG as configured} (the old path)
        against the same dataset with {ELEVATIONS_DEG = the uniform 1.33-deg lattice at the vertical phase the old path
        drew for that frame}; np.random / random seeded 1000 + index inside every __getitem__. Every training sample
        (points, boxes, names, all keys, dtype included) must be equal. Exit 1 otherwise.
    python analysis/item146_part2_checks.py boxes <lattice cfg> <twin cfg> <n> <out.json>
        The lattice row's training samples on n strided frames against the twin's (O2's loader, no thinning) on the same
        frames (rule 4): Waymo TOP rows recovered (64 expected) and rows kept per frame, points per frame, trained boxes
        per class per frame with and without the thinning (the recount drops boxes the thinning empties), points per Car
        box, no non-positive class label, and CenterHead's assigned targets on batches of 3 (positive boxes against
        heatmap peaks per class). Exit 1 if a frame's rows are not 64, a class label is <= 0, or Car peaks differ from Car
        positives by more than 2 %.
The equal-density control's calibration and targets: analysis/item143_eq_checks.py's `boxes` with no block (eqboxes
below). Its count gate: analysis/arm_point_count_bins.py measure / gate.
    python analysis/item146_part2_checks.py eqboxes <eq cfg> <n> <out.json>
"""
import json
import random
import sys

import numpy as np

sys.path.insert(0, '.')
import item143_eq_checks as m143  # noqa: E402

UNIFORM_J = range(-20, 10)       # 1.33-deg lattice lines from -26.6 to +12.0 deg: covers Waymo TOP's -17.7 .. +2.4
PEAK_TOL = 0.02


def uniform_table(phase_v, spacing_deg=1.33):
    """The uniform lattice SPACING_DEG draws at `phase_v`, as an ELEVATIONS_DEG table in degrees."""
    return [float((j + phase_v) * spacing_deg) for j in UNIFORM_J]


def _record_phases(store):
    """Wrap waymo_rings.ring_pattern_mask so each call appends (phase_v, len(kept rows)) to `store`."""
    from pcdet.datasets.waymo import waymo_rings as wr
    orig = wr.ring_pattern_mask

    def rec(beam, col, inc_desc, spacing_deg, az_res_deg, phase_v, phase_h, width=wr.W_TOP, elevations_deg=None):
        keep, kept = orig(beam, col, inc_desc, spacing_deg, az_res_deg, phase_v, phase_h, width=width,
                          elevations_deg=elevations_deg)
        store.append(dict(phase_v=float(phase_v), kept_rows=int(len(kept))))
        return keep, kept
    wr.ring_pattern_mask = rec
    return orig


def _record_rows(store):
    """Wrap waymo_rings.top_beam_ids so each call appends the number of TOP rows recovered."""
    from pcdet.datasets.waymo import waymo_rings as wr
    orig = wr.top_beam_ids

    def rec(*a, **k):
        out = orig(*a, **k)
        store.append(int(out[4]['rows']))
        return out
    wr.top_beam_ids = rec
    return orig


def identity(lat_cfg_path, n, out):
    m143._setup()
    from easydict import EasyDict
    from pcdet.datasets.waymo.waymo_dataset import WaymoDataset
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    cfg = m143.load_cfg(lat_cfg_path)
    rp = cfg.DATA_CONFIG.RING_PATTERN
    assert rp.get('ELEVATIONS_DEG', None) is not None and rp.get('SPACING_DEG', None) is None, rp
    ds = m143.build(cfg, None, logger)
    base_rp = EasyDict(TOP_CALIB=rp.TOP_CALIB, SPACING_DEG=1.33, AZ_RES_DEG=rp.AZ_RES_DEG, TOP_ONLY=rp.TOP_ONLY,
                       RECOUNT_GT_POINTS=rp.RECOUNT_GT_POINTS)
    m143.seed_inside_getitem(WaymoDataset)
    frames = m143.strided(len(ds), n)
    phases = []
    _record_phases(phases)
    mism, kept_base, kept_test = [], [], []
    for c, i in enumerate(frames):
        ds.ring_pattern_cfg = base_rp
        k0 = len(phases)
        d0 = ds[i]
        assert len(phases) == k0 + 1, 'the old path drew %d times for frame %d' % (len(phases) - k0, i)
        pv = phases[-1]['phase_v']
        kept_base.append(phases[-1]['kept_rows'])
        ds.ring_pattern_cfg = EasyDict(TOP_CALIB=rp.TOP_CALIB, ELEVATIONS_DEG=uniform_table(pv), AZ_RES_DEG=rp.AZ_RES_DEG,
                                       TOP_ONLY=rp.TOP_ONLY, RECOUNT_GT_POINTS=rp.RECOUNT_GT_POINTS)
        d1 = ds[i]
        kept_test.append(phases[-1]['kept_rows'])
        bad = m143.compare_samples(d0, d1)
        if bad:
            mism.append(dict(index=int(i), frame_id=str(d0.get('frame_id')), keys=bad))
        if c % 10 == 0:
            logger.info('identity frame %d / %d' % (c, len(frames)))
    res = dict(check='identity', cfg=lat_cfg_path, frames=len(frames), mismatches=mism,
               kept_rows_base=kept_base, kept_rows_test=kept_test, passed=bool(len(frames) >= 40 and not mism))
    m143._dump(out, res)
    print('identity: %d frames, %d mismatching -> %s' % (len(frames), len(mism), 'PASS' if res['passed'] else 'FAIL'))
    return 0 if res['passed'] else 1


def boxes(lat_cfg_path, twin_cfg_path, n, out):
    m143._setup()
    import torch
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    from pcdet.datasets.waymo.waymo_dataset import WaymoDataset
    from pcdet.utils import common_utils
    logger = common_utils.create_logger()
    cfg = m143.load_cfg(lat_cfg_path)
    twin = m143.load_cfg(twin_cfg_path)
    ds = m143.build(cfg, None, logger)
    dt = m143.build(twin, None, logger)
    assert [i['frame_id'] for i in ds.infos] == [i['frame_id'] for i in dt.infos], 'the two loaders list other frames'
    m143.seed_inside_getitem(WaymoDataset)
    phases, rows = [], []
    _record_phases(phases)
    _record_rows(rows)
    names = list(cfg.CLASS_NAMES)
    k = len(names)
    pc = np.asarray(cfg.DATA_CONFIG.POINT_CLOUD_RANGE)

    def in_grid(p):
        return int(np.sum(np.all((p[:, :3] >= pc[:3]) & (p[:, :3] < pc[3:]), axis=1)))

    def car_points(d):
        b = d['gt_boxes']
        if not len(b):
            return []
        b = b[b[:, 7] == 1]
        if not len(b):
            return []
        return roiaware_pool3d_utils.points_in_boxes_cpu(np.ascontiguousarray(d['points'][:, :3], dtype=np.float32),
                                                         np.ascontiguousarray(b[:, :7], dtype=np.float32)).sum(1).tolist()

    frames = m143.strided(len(ds), n)
    lat_boxes, twin_boxes = np.zeros(k, int), np.zeros(k, int)
    pts_lat, pts_twin, kept, rows_seen, car_lat, car_twin, bad_labels = [], [], [], [], [], [], 0
    batches, cur = [], []
    for c, i in enumerate(frames):
        r0 = len(rows)
        d = ds[i]
        rows_seen.extend(rows[r0:])
        kept.append(phases[-1]['kept_rows'])
        e = dt[i]
        assert d['frame_id'] == e['frame_id'], (d['frame_id'], e['frame_id'])
        for cls in range(k):
            lat_boxes[cls] += int(np.sum(d['gt_boxes'][:, 7] == cls + 1)) if len(d['gt_boxes']) else 0
            twin_boxes[cls] += int(np.sum(e['gt_boxes'][:, 7] == cls + 1)) if len(e['gt_boxes']) else 0
        bad_labels += int(np.sum(d['gt_boxes'][:, 7] <= 0)) if len(d['gt_boxes']) else 0
        pts_lat.append(in_grid(d['points'])); pts_twin.append(in_grid(e['points']))
        car_lat.extend(car_points(d)); car_twin.extend(car_points(e))
        if len(batches) < 4:
            cur.append(d)
            if len(cur) == 3:
                batches.append(cur); cur = []
        if c % 50 == 0:
            logger.info('boxes frame %d / %d' % (c, len(frames)))
    head, fmap = m143.head_for(cfg, cfg.DATA_CONFIG, ds)
    pos, peak = np.zeros(k, int), np.zeros(k, int)
    for bt in batches:
        batch = ds.collate_batch(bt)
        t = head.assign_targets(torch.from_numpy(batch['gt_boxes']).float(), feature_map_size=list(fmap))
        gt = batch['gt_boxes']
        for h, hn in enumerate(head.class_names_each_head):
            for j, cname in enumerate(hn):
                cls = names.index(cname)
                pos[cls] += int((gt[:, :, 7] == cls + 1).sum())
                peak[cls] += int(t['heatmaps'][h][:, j].eq(1).sum())
    car_ok = pos[0] > 0 and abs(peak[0] - pos[0]) <= PEAK_TOL * pos[0]
    rows_ok = bool(rows_seen) and all(r == 64 for r in rows_seen)
    res = dict(check='boxes', cfg=lat_cfg_path, twin=twin_cfg_path, frames=len(frames),
               top_rows_recovered=dict(frames=len(rows_seen), not_64=int(sum(r != 64 for r in rows_seen))),
               kept_rows=dict(min=int(min(kept)), max=int(max(kept)), mean=float(np.mean(kept))),
               in_grid_points_per_frame=dict(lattice=float(np.mean(pts_lat)), twin=float(np.mean(pts_twin)),
                                             ratio=float(np.sum(pts_lat) / max(np.sum(pts_twin), 1))),
               trained_boxes_per_frame={names[c]: dict(lattice=float(lat_boxes[c] / len(frames)),
                                                       twin=float(twin_boxes[c] / len(frames)),
                                                       dropped_share=float(1 - lat_boxes[c] / twin_boxes[c]) if twin_boxes[c] else None)
                                        for c in range(k)},
               car_points_median=dict(lattice=float(np.median(car_lat)) if car_lat else None,
                                      twin=float(np.median(car_twin)) if car_twin else None),
               non_positive_labels=int(bad_labels),
               targets=dict(batches=len(batches), positives={names[c]: int(pos[c]) for c in range(k)},
                            peaks={names[c]: int(peak[c]) for c in range(k)}, car_peaks_match=bool(car_ok)))
    res['passed'] = bool(rows_ok and bad_labels == 0 and car_ok)
    m143._dump(out, res)
    return 0 if res['passed'] else 1


def eqboxes(eq_cfg_path, n, out):
    np.random.seed(0); random.seed(0)
    return m143.boxes(eq_cfg_path, None, n, out)


if __name__ == '__main__':
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == 'identity':
        sys.exit(identity(a[0], int(a[1]), a[2]))
    if cmd == 'boxes':
        sys.exit(boxes(a[0], a[1], int(a[2]), a[3]))
    if cmd == 'eqboxes':
        sys.exit(eqboxes(a[0], int(a[1]), a[2]))
    sys.exit(__doc__)
