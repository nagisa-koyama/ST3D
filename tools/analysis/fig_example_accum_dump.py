"""One training frame per accumulated source with an unoccluded car ahead, for a figure like the manuscript's Fig. 1 on accumulation
(the user, 2026-12-29: 「並行して独立な図1相当の図も作ってください」). ANALYSIS only: labels pick frames for a figure, never for a
method; nothing is trained. CPU.

From ST3D/tools inside the container:
    python analysis/fig_example_accum_dump.py --part boston|singapore|lyft40|lyft64|pandaset|waymo --out /home/koyama/data/fig_examples/accum_20261229

  boston, singapore   the nuScenes platforms of the N->K / N->W runs: <part>_single (one frame), <part>_accum (22 / 17 frames, the
                      accumulated run's block), <part>_eq (the same thinned at random to one frame's points per 1.5-m bin, the
                      single-frame-density run's block, item 143, calibrated on 1,000 frames as train.py does)
  pandaset            Fig. 1's frame on PandaSet-64: pandar64_single, _accum (2 frames, 41381 / 41382), _eq (item 151)
  lyft40, lyft64      Fig. 1's Lyft frames: <part>_single, _accum (4 / 2 frames), _eq (built here as item 143 builds nuScenes')
  waymo               Fig. 1's Waymo frame as the N->W target view (all five LiDARs, evaluation mode, TRAIN split)
Waymo is the target of every column (the user, 2026-12-29: 「ターゲットをWaymoにして」, 「先行車がいるシーンを選定。Fig1と同じシーンでいい」).

Depths by rule M4 toward Waymo, 150,000 voxels: nuScenes 22 / 17 (trained); Lyft-40 4 (N* 4, N_cap 4, item 146's L_40->W run at 7c56499);
Lyft-64 2 and PandaSet-64 2 (both sparser than Waymo at one frame, item 147; N_cap 2: at 3 frames 38 % of the Lyft-64 anchors exceed the
limit, item 137; PandaSet-64 item 138). No detector is trained on Lyft->Waymo or PandaSet-64->Waymo: those columns are illustration only.

--moving takes another frame by the same rule for a car ahead, on which the vehicle moves, over the accumulated frames, a distance between
the quartiles of its platform's TRAIN frames (/home/koyama/data/fig_examples/accum_20261229/ego_motion.json, poses only). Fig. 1's Boston and
Lyft-40 frames were taken by a standing vehicle (0.3 and 0.0 m), as 23 % and 7 % of those platforms' frames are; its accumulated scan lines
repeat one another instead of filling the gaps.
nuScenes frame: Fig. 1's rule for a car ahead (fig_example_preceding_car_dump.py, conditions 1 to 4) and, before the keyframe, as
many distinct real sweeps as the run accumulates. Boston takes Fig. 1's own frame when it has them.
Every cloud is the loader's training-mode output, augmentation off, np.random seeded with 666 before the sample, loader frame
(SHIFT_COOR applied). Checked: the single frame and the thinned cloud lie inside the accumulated cloud (1 mm).
"""
import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_example_preceding_car_dump as pc  # noqa: E402
import fig_example_clouds_dump_a4 as a4  # noqa: E402

fx, sp = pc.fx, pc.sp
MOTION = Path('/home/koyama/data/fig_examples/accum_20261229/ego_motion.json')
FIG1 = Path('/home/koyama/data/fig_examples/scan_pattern_20261227/preceding_car')
EQ_NUS = 'cfgs/da-ieee-access-analysis/item143/centerpoint-item143-eq-nuscenes2waymo.yaml'
ACC_PS = 'cfgs/da-ieee-access-b1/centerpoint-accum-pandaset-spin2flash-115ep-rule150k.yaml'
EQ_PS = 'cfgs/da-ieee-access-analysis/item151/centerpoint-item151-ps2pf-eq.yaml'
LYFT = {'lyft40': ('cfgs/da-ieee-access-analysis/item147/centerpoint-item147-ol40-on-waymo.yaml', 'LYFT_40BEAM', 4),
        'lyft64': ('cfgs/da-ieee-access-analysis/item147/centerpoint-item147-ol64-on-waymo.yaml', None, 2)}
PLATFORM = {'boston': ('NUSCENES_N008', 'n008', 22), 'singapore': ('NUSCENES_N015', 'n015', 17)}


def calibrated(path, block, ctx):
    """The equal-density run's dataset with the calibration installed as train.py installs it, and its keep rates."""
    import item143_eq_checks as E
    cfg = E.load_cfg(path)
    ds = E.build(cfg, block, ctx['logger'])
    np.random.seed(0)
    _, _, rate, _ = E.calibrate(cfg, block, ds, ctx['logger'])
    return ds, [round(float(x), 4) for x in rate]


def summary(ctx, tag, clouds, box, age):
    """Points of each view: all, and inside the picked car's box; the age (frames or s before the anchor) of the thinned cloud."""
    s = {k: dict(points=int(len(v)), on_the_car=int(sp.points_in_box(v, box))) for k, v in clouds.items()}
    s['eq_share_of_the_last_frame'] = round(float((age == 0).mean()), 4)
    s['eq_distinct_frames'] = int(len(np.unique(age)))
    ctx['counts'][tag] = s


def usual_motion(ctx, part, depth):
    """keep(info) for --moving: `depth` distinct frames, and a distance between the platform's quartiles."""
    lo, _, hi = json.loads(MOTION.read_text())[part]['quartiles_m']
    ctx['search']['ego_distance_m'] = [lo, hi]

    def keep(info):
        s = a4.sweep_summary(info, depth - 1)
        return s['distinct_in_first_n'] == depth - 1 and lo <= s['oldest_origin_distance_m'] <= hi
    return keep


def file_box(d, box):
    g = np.asarray(d['gt_boxes'], dtype=np.float64)
    k = int(np.argmin(np.hypot(g[:, 0] - box[0], g[:, 1] - box[1])))
    assert np.hypot(g[k, 0] - box[0], g[k, 1] - box[1]) < 0.05, (g[k], box)
    return g[k, :7]


def nuscenes(ctx, rep, part):
    block, vehicle, depth = PLATFORM[part]
    c = fx.load_cfg(a4.A4_TEACHER)
    blk = c.DATA_CONFIGS[block]
    assert int(blk.MAX_SWEEPS) == depth and blk.VEHICLE == vehicle, (blk.MAX_SWEEPS, blk.VEHICLE)
    one = copy.deepcopy(blk)
    one.MAX_SWEEPS = 1
    ds, d1 = fx.build(c, blk, True, ctx['logger']), fx.build(c, one, True, ctx['logger'])
    names = [Path(x['lidar_path']).stem for x in ds.infos]
    assert names == [Path(x['lidar_path']).stem for x in d1.infos]
    at = {n: i for i, n in enumerate(names)}

    usual = usual_motion(ctx, part, depth) if ctx['moving'] else None

    def enough(i):
        if usual is not None:
            return usual(ds.infos[i])
        return a4.sweep_summary(ds.infos[i], depth - 1)['distinct_in_first_n'] == depth - 1
    fig1 = json.loads((FIG1 / 'manifest.json').read_text())
    n1 = fig1['frames']['nuscenes']
    if part == 'boston' and not ctx['moving'] and n1 in at and enough(at[n1]):
        i, rec = at[n1], dict(fig1['picked']['nuscenes'], note='the frame of Fig. 1 (d)')
    else:
        i, rec = pc.pick_preceding('nuscenes', ctx, len(names), lambda j: (ds.infos[j]['gt_boxes'], ds.infos[j]['gt_names'], (0.0, 0.0, 0.0)),
                                   lambda j: d1.get_lidar_with_sweeps(j, max_sweeps=1), names, keep=lambda n: enough(at[n]))
    info, o = ds.infos[i], fx.shift_of(blk)
    k = int(np.argmin(np.hypot(*(np.asarray(info['gt_boxes'], np.float64)[:, :2] - np.array(rec['box'][:2])).T)))
    v = info.get('gt_boxes_velocity', info.get('gt_velocity'))
    speed = None if v is None else np.asarray(v, np.float64)[k, :2]
    b9 = np.asarray(info['gt_boxes'], np.float64)[k]
    speed = b9[7:9] if speed is None and len(b9) >= 9 else speed
    rec.update(speed_m_s=None if speed is None else round(float(np.hypot(*speed)), 2), sweeps=a4.sweep_summary(info, depth - 1))
    eq, rate = calibrated(EQ_NUS, block, ctx)
    assert Path(eq.infos[i]['lidar_path']).stem == names[i]
    d = {'single': fx.sample(d1, i), 'accum': fx.sample(ds, i), 'eq': fx.sample(eq, i)}
    for x in d.values():
        fx.check_frame(x, names[i])
    p = {r: np.asarray(x['points'])[:, :3] for r, x in d.items()}
    raw = fx.shifted(ds.get_lidar_with_sweeps(i, max_sweeps=depth), blk)
    lag = {r: fx.match_values(raw[:, :3], raw[:, -1], p[r]).astype(np.float32) for r in ('accum', 'eq')}
    for r in ('single', 'eq'):
        fx.match_values(p['accum'], np.zeros(len(p['accum'])), p[r])
    assert len(np.unique(lag['accum'])) == depth
    box = file_box(d['accum'], rec['box'])
    for r in ('single', 'accum', 'eq'):
        fx.save(ctx, '%s_%s' % (part, r), dict(d[r], gt_boxes=d['accum']['gt_boxes'], gt_names=d['accum'].get('gt_names', [])),
                dict(box=box, time_lag=lag.get(r, np.zeros(len(p[r]), np.float32))),
                dict(dataset='nuScenes (%s)' % part, split='train', config=EQ_NUS if r == 'eq' else a4.A4_TEACHER, frames=1 if r == 'single' else depth), names[i], o)
    summary(ctx, part, p, box, lag['eq'])
    rep.update(frame=names[i], picked=rec, rate=rate, depth=depth)


def lyft(ctx, rep, part):
    """Fig. 1's frame of one Lyft platform. The equal-density block is item 143's recipe on this platform's source block."""
    import item143_eq_checks as E
    from easydict import EasyDict
    from pcdet.datasets.point_calibration import source_data_config
    path, block, depth = LYFT[part]

    def cfg_at(n, thin=False):
        c = fx.load_cfg(path)
        b = source_data_config(c, block)
        assert int(b.MAX_SWEEPS) == 1
        b.MAX_SWEEPS = n
        if thin:
            b.update(HIST_DIST_ON_THE_FLY=True, HIST_DIST_IN_GRID=True, HIST_DIST_FRAMES=1000, HIST_DIST_BINS=50, HIST_DIST_MAX_DIST=75.0,
                     HIST_DIST_REFERENCE_CFG=path)
            if block:
                b.HIST_DIST_REFERENCE_BLOCK = block
            k = [q.NAME for q in b.DATA_PROCESSOR].index('shuffle_points') + 1
            b.DATA_PROCESSOR = b.DATA_PROCESSOR[:k] + [EasyDict(NAME='sample_points_hist_based', MIN_HIST_BIN_FRACTION=0.0)] + b.DATA_PROCESSOR[k:]
        return c, b
    fig1 = json.loads((FIG1 / 'manifest.json').read_text())
    frame, rec = fig1['frames'][part], dict(fig1['picked'][part])
    (c1, b1), (cn, bn), (ce, be) = cfg_at(1), cfg_at(depth), cfg_at(depth, thin=True)
    d1, ds, eq = (fx.build(c, b, True, ctx['logger']) for c, b in ((c1, b1), (cn, bn), (ce, be)))
    names = [Path(x['lidar_path']).stem for x in ds.infos]
    i = names.index(frame)
    if ctx['moving']:
        usual, at = usual_motion(ctx, part, depth), {n: k for k, n in enumerate(names)}
        i, rec = pc.pick_preceding(part, ctx, len(names), lambda j: (ds.infos[j]['gt_boxes'], ds.infos[j]['gt_names'], (0.0, 0.0, 0.0)),
                                   lambda j: d1.get_lidar_with_sweeps(j, max_sweeps=1), names, keep=lambda n: usual(ds.infos[at[n]]))
        frame = names[i]
    sweeps = a4.sweep_summary(ds.infos[i], depth - 1)
    assert sweeps['distinct_in_first_n'] == depth - 1, 'Fig. 1\'s frame lacks %d earlier frames: %s' % (depth - 1, sweeps)
    rec.update(sweeps=sweeps, note='another frame than Fig. 1\'s (--moving)' if ctx['moving'] else 'the frame of Fig. 1')
    np.random.seed(0)
    _, _, rate, _ = E.calibrate(ce, block, eq, ctx['logger'])
    d = {r: fx.sample(x, i) for r, x in (('single', d1), ('accum', ds), ('eq', eq))}
    for x in d.values():
        fx.check_frame(x, frame)
    p = {r: np.asarray(x['points'])[:, :3] for r, x in d.items()}
    raw = fx.shifted(ds.get_lidar_with_sweeps(i, max_sweeps=depth), bn)
    lag = {r: fx.match_values(raw[:, :3], raw[:, -1], p[r]).astype(np.float32) for r in p}
    for r in ('single', 'eq'):
        fx.match_values(p['accum'], np.zeros(len(p['accum'])), p[r])
    assert len(np.unique(lag['accum'])) == depth and (lag['single'] == 0).all()
    box = file_box(d['accum'], rec['box'])
    for r in ('single', 'accum', 'eq'):
        fx.save(ctx, '%s_%s' % (part, r), dict(d[r], gt_boxes=d['accum']['gt_boxes'], gt_names=d['accum'].get('gt_names', [])),
                dict(box=box, time_lag=lag[r]), dict(dataset='Lyft (%s)' % part, split='train', config=path, frames=1 if r == 'single' else depth),
                frame, fx.shift_of(bn))
    summary(ctx, part, p, box, lag['eq'])
    rep.update(frame=frame, picked=rec, rate=[round(float(x), 4) for x in rate], depth=depth)


def pandaset(ctx, rep, part):
    c = fx.load_cfg(ACC_PS)
    blk = c.DATA_CONFIG
    assert int(blk.MAX_SWEEPS) == 2 and blk.get('LIDAR_DEVICE', 0) == 0
    one = copy.deepcopy(blk)
    one.MAX_SWEEPS = 1
    ds, d1 = fx.build(c, blk, True, ctx['logger']), fx.build(c, one, True, ctx['logger'])
    fig1 = json.loads((FIG1 / 'manifest.json').read_text())
    key, rec = fig1['frames']['pandar64'], fig1['picked']['pandar64']
    i = [fx.pandaset_key(x) for x in ds.pandaset_infos].index(key)
    eq, rate = calibrated(EQ_PS, None, ctx)
    assert fx.pandaset_key(eq.pandaset_infos[i]) == key
    d = {r: fx.pandaset_sample(x, i) for r, x in (('single', d1), ('accum', ds), ('eq', eq))}
    p = {r: np.asarray(x['points'])[:, :3] for r, x in d.items()}
    last = set(fx.point_keys(p['single']).tolist())
    age = {r: np.array([0 if q in last else 1 for q in fx.point_keys(p[r]).tolist()], np.int8) for r in p}
    for r in ('single', 'eq'):
        fx.match_values(p['accum'], np.zeros(len(p['accum'])), p[r])
    with np.load(FIG1 / 'pandar64_oracle.npz') as z:
        origin = z['origin']
        rep['single_equals_fig1'] = bool(sp.same_cloud(p['single'], z['points']))
    box = file_box(d['accum'], rec['box'])
    for r in ('single', 'accum', 'eq'):
        fx.save(ctx, 'pandar64_%s' % r, dict(d[r], gt_boxes=d['accum']['gt_boxes'], gt_names=d['accum'].get('gt_names', [])),
                dict(box=box, sweep=age[r]), dict(dataset='PandaSet (Pandar64)', split='train', config=EQ_PS if r == 'eq' else ACC_PS,
                                                  frames=1 if r == 'single' else 2), key, origin)
    summary(ctx, part, p, box, age['eq'])
    rep.update(frame=key, picked=rec, rate=rate, depth=2)


def waymo(ctx, rep, part):
    from pcdet.datasets import point_calibration as pcal
    fig1 = json.loads((FIG1 / 'manifest.json').read_text())
    frame, rec = fig1['frames']['waymo'], fig1['picked']['waymo']
    cs = fx.load_cfg(a4.A4_STUDENT)
    wcfg, split = pcal.calibration_target_config(cs.DATA_CONFIG_TAR)
    ds = fx.build(cs, wcfg, False, ctx['logger'])
    ids = [x['frame_id'] for x in ds.infos]
    if frame not in ids:                    # the view may hold every n-th frame only
        wcfg = copy.deepcopy(wcfg)
        for k in ('SAMPLED_INTERVAL', 'DATA_INTERVAL'):
            if k in wcfg:
                wcfg[k] = {s: 1 for s in wcfg[k]} if isinstance(wcfg[k], dict) else 1
        ds = fx.build(cs, wcfg, False, ctx['logger'])
        ids = [x['frame_id'] for x in ds.infos]
        rep['note'] = 'the frame is not one of the student\'s sampled frames; same view at interval 1'
    i = ids.index(frame)
    calib = fx.load_cfg(fx.CFG['w2n_lat']).DATA_CONFIG.RING_PATTERN.TOP_CALIB
    _, _, _, origin = fx.waymo_stored(ds, ds.infos[i], calib)
    d = fx.sample(ds, i)
    fx.check_frame(d, frame)
    b = np.asarray(rec['box'], np.float64).copy()
    b[2] += fx.shift_of(wcfg)[2]
    b[:2] += fx.shift_of(wcfg)[:2]
    fx.save(ctx, 'waymo_target', d, dict(box=b), dict(dataset='Waymo (five LiDARs)', split=split, config=a4.A4_STUDENT + ' (DATA_CONFIG_TAR)'), frame, origin)
    p = np.asarray(d['points'])[:, :3]
    ctx['counts'][part] = dict(points=int(len(p)), on_the_car=int(sp.points_in_box(p, b)))
    rep.update(frame=frame, picked=rec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', required=True, choices=['boston', 'singapore', 'lyft40', 'lyft64', 'pandaset', 'waymo'])
    ap.add_argument('--moving', action='store_true')
    a = ap.parse_args()
    assert not a.moving or a.part in ('boston', 'lyft40', 'lyft64'), 'only the platforms whose Fig. 1 frame stands still or nearly so'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(fx.TOOLS)
    sys.path.insert(0, str(fx.TOOLS))
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    head = subprocess.run(['git', '-C', str(fx.TOOLS), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    ctx = dict(out=out, logger=common_utils.create_logger(), files=[], counts={}, calibration={}, checks={}, frames={}, picked={},
               search={}, calib_frames=None, moving=a.moving, class_names=['Car', 'Pedestrian', 'Cyclist'])
    rep = dict(part=a.part, st3d_commit=head, seed=fx.SEED)
    (nuscenes if a.part in PLATFORM else lyft if a.part in LYFT else globals()[a.part])(ctx, rep, a.part)
    rep.update(counts=ctx['counts'], search=ctx['search'], files=ctx['files'])
    (out / ('manifest_%s.json' % a.part)).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ('rate', 'files')}, default=str), flush=True)


if __name__ == '__main__':
    main()
