"""Elevations at which cars 10 to 50 m away are hit, measured, to check the shaded band of w2l40_line_matching_fig.py (user 2026-12-28:
「車が見える角度はどのように求めた？」). ANALYSIS, CPU only; labels delimit cars. The band is geometry: flat ground, a car body from 0.2 to
1.55 m, Waymo's sensor height, i.e. atan((0.2 - h) / 10 m) to atan((1.55 - h) / 50 m).

Per dataset, 200 strided TRAIN frames, recorded points inside labelled cars 3.5-5.5 m long (lowest 0.2 m left out) at 10-50 m: percentiles of
the points' elevation about the sensor, and over cars of each car's lowest and highest point.
Run from ST3D/tools inside the container: python3 analysis/w2l40_car_elevations.py --out /home/koyama/data/w2l40_views/car_elevations.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w2l40_range_views_dump as v  # noqa: E402
fx = v.fx
Q = (1, 2.5, 5, 50, 95, 97.5, 99)


def stats(per_car, height):
    p = np.concatenate(per_car)
    lo, hi = np.array([c.min() for c in per_car]), np.array([c.max() for c in per_car])
    g = lambda x: dict(zip(map(str, Q), np.round(np.percentile(x, Q), 2).tolist()))
    band = [round(float(np.degrees(np.arctan2(z - height, r))), 2) for z, r in ((0.2, 10), (1.55, 50))]
    return dict(cars=len(per_car), points=int(len(p)), sensor_height=round(float(height), 3), geometry=band, points_elev=g(p), lowest=g(lo), highest=g(hi),
                share_of_points_inside_geometry=round(float(((p >= band[0]) & (p <= band[1])).mean()), 3),
                share_inside_drawn=round(float(((p >= -11.2) & (p <= -0.6)).mean()), 3))


def collect(xyz, origin, boxes, out):
    for b in boxes:
        if not 10 <= np.hypot(b[0] - origin[0], b[1] - origin[1]) < 50:
            continue
        q = xyz[v.on_car(xyz, b)] - origin
        if len(q) >= 5:
            out.append(np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=200)
    a = ap.parse_args()
    os.chdir(fx.TOOLS)
    import _init_path  # noqa: F401
    from pcdet.utils import common_utils
    ctx, res = dict(logger=common_utils.create_logger()), {}
    for name, path, ground in (('lyft40', v.I146 % 'lattice', -1.706), ('nuscenes', fx.CFG['w2n_lat'], None)):
        ds, tcfg = v.target_view(path, ctx)
        per = []
        for i in v.strided(len(ds.infos), a.frames):
            xyz = ds.get_lidar_with_sweeps(i, max_sweeps=1)[:, :3].astype(float)
            collect(xyz, np.zeros(3), v.cars_of(ds.infos[i]['gt_boxes'], ds.infos[i]['gt_names'], {'car'}), per)
        res[name] = stats(per, -ground if ground else 1.84)
        print(name, json.dumps(res[name]), flush=True)
    full = fx.load_cfg(fx.CFG['waymo_full'])
    ds, per = fx.build(full, full.DATA_CONFIG, True, ctx['logger']), []
    calib = fx.load_cfg(v.I146 % 'lattice').DATA_CONFIG.RING_PATTERN.TOP_CALIB
    for i in v.strided(len(ds.infos), a.frames):
        info = ds.infos[i]
        stored, _, lidar, origin = fx.waymo_stored(ds, info, calib)
        collect(np.asarray(stored)[lidar == 0, :3].astype(float), np.asarray(origin, float),
                v.cars_of(info['annos']['gt_boxes_lidar'], info['annos']['name'], {'Vehicle', 'Car'}), per)
    res['waymo'] = stats(per, 2.184)
    print('waymo', json.dumps(res['waymo']), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
