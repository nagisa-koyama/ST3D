"""The equal-density clouds of Fig. 3's two source frames, for a trial of that figure with the detectors (a), (b), (c) of the
manuscript's main table side by side (the user, 2026-12-29: 「Figure 1と同じものを蓄積について描くのは可能？」, then yes to a trial).
ANALYSIS only: it reads loaders and labels for a figure, trains nothing, and no training code imports it. CPU.

From ST3D/tools inside the container:
    python analysis/fig_rule_controls_dump.py --out /home/koyama/data/fig_rule_scenes_20261227/controls_20261229

  N1_nuscenes_eq       the nuScenes (Boston) keyframe of Fig. 3 (e) / (f): 22 frames accumulated, then thinned at random to one
                       frame's points per 1.5-m bin, as the single-frame-density run loads it (item 143 EQ, Boston block),
                       calibrated on 1,000 frames as train.py does
  P1_pandar64_random   the PandaSet-64 frame of Fig. 3 (b) / (c), downsampled at random to the scan-pattern run's points per
                       range bin (31539's config), calibrated likewise
Both: training-mode loader output, augmentation off, np.random seeded with 666 before the sample, loader frame. Checked: every
point is a point of the accumulated (recorded) cloud of the existing file, and that file's boxes, origin and window are kept.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_example_clouds_dump as fx  # noqa: E402

SCENES = Path('/home/koyama/data/fig_rule_scenes_20261227')
EQ = 'cfgs/da-ieee-access-analysis/item143/centerpoint-item143-eq-nuscenes2waymo.yaml'
IN_GRID = 74.0


def subset(a, b, tol=1e-3):
    """True if every row of a is a row of b (x, y, z at tol; match_values raises when one is not found)."""
    try:
        fx.match_values(b, np.zeros(len(b)), a, q=tol)
        return True
    except Exception as e:          # noqa: BLE001  (the reason is printed; the caller refuses the file)
        print('[subset] %r' % e, flush=True)
        return False


def bins(p, origin):
    r = np.hypot(p[:, 0] - origin[0], p[:, 1] - origin[1])
    return np.histogram(r, bins=np.arange(0.0, IN_GRID, 10.0))[0].tolist()


def view_of(z):
    return dict(cars=z['cars'], centre_deg=z['centre_deg'])


def nuscenes(ctx, rep):
    import item143_eq_checks as E
    with np.load(SCENES / 'N1_nuscenes_accum.npz', allow_pickle=True) as z:
        acc, lag, view, tok = z['points'], z['time_lag'], view_of(z), str(z['token'])
        origin, acc_boxes = z['origin'], z['gt_boxes']
    with np.load(SCENES / 'N1_nuscenes_single.npz', allow_pickle=True) as z:
        one = z['points']
    cfg = E.load_cfg(EQ)
    ds = E.build(cfg, fx.NUS_BLOCK, ctx['logger'])
    np.random.seed(0)
    src, ref, rate, _ = E.calibrate(cfg, fx.NUS_BLOCK, ds, ctx['logger'])
    i = [x['token'] for x in ds.infos].index(tok)
    d = fx.sample(ds, i)
    assert Path(ds.infos[i]['lidar_path']).stem == str(d['frame_id']), d['frame_id']
    p = np.asarray(d['points'])[:, :3]
    assert subset(p, acc), 'the thinned cloud is not inside the accumulated one'
    t = fx.match_values(acc, lag, p).astype(np.float32)
    fx.save(ctx, 'N1_nuscenes_eq', dict(d, gt_boxes=acc_boxes), dict(view, token=np.asarray(tok), time_lag=t),
            dict(dataset='nuScenes (Boston)', split='train', config=EQ), d['frame_id'], origin)
    rep['nuscenes'] = dict(points=dict(single=len(one), eq=len(p), accum=len(acc)), rate=[round(float(x), 4) for x in rate],
                           per_10m=dict(single=bins(one, origin), eq=bins(p, origin), accum=bins(acc, origin)),
                           keyframe_share=float((t == 0).mean()), frames_in_cloud=int(len(np.unique(t))))


def pandaset(ctx, rep):
    with np.load(SCENES / 'P1_pandar64_full.npz', allow_pickle=True) as z:
        full, view, frame, origin, boxes = z['points'], view_of(z), str(z['frame_id']), z['origin'], z['gt_boxes']
    with np.load(SCENES / 'P1_pandar64_scanpattern.npz', allow_pickle=True) as z:
        lat = z['points']
    cfg = fx.load_cfg(fx.CFG['ps2n_den'])
    ds = fx.build(cfg, cfg.DATA_CONFIG, True, ctx['logger'])
    np.random.seed(0)
    cal, _ = fx.install_calibration(ctx, cfg, ds)
    i = [fx.pandaset_key(x) for x in ds.pandaset_infos].index(frame)
    d = fx.pandaset_sample(ds, i)
    p = np.asarray(d['points'])[:, :3]
    assert subset(p, full), 'the random cloud is not inside the recorded one'
    fx.save(ctx, 'P1_pandar64_random', dict(d, gt_boxes=boxes), view,
            dict(dataset='PandaSet (Pandar64)', split='train', config=fx.CFG['ps2n_den']), frame, origin)
    rep['pandaset'] = dict(points=dict(full=len(full), random=len(p), scanpattern=len(lat)), calibration=cal,
                           per_10m=dict(full=bins(full, origin), random=bins(p, origin), scanpattern=bins(lat, origin)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--parts', nargs='+', default=['pandaset', 'nuscenes'])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(fx.TOOLS)
    sys.path.insert(0, str(fx.TOOLS))
    import _init_path  # noqa: F401  (before any pcdet import)
    from pcdet.utils import common_utils
    head = subprocess.run(['git', '-C', str(fx.TOOLS), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    for part in a.parts:
        ctx = dict(out=out, logger=common_utils.create_logger(), files=[], counts={}, calibration={}, calib_frames=None,
                   class_names=['Car', 'Pedestrian', 'Cyclist'])
        rep = dict(st3d_commit=head, seed=fx.SEED)
        globals()[part](ctx, rep)
        rep['files'] = ctx['files']
        (out / ('manifest_%s.json' % part)).write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps({k: v for k, v in rep[part].items() if k != 'rate'}), flush=True)


if __name__ == '__main__':
    main()
