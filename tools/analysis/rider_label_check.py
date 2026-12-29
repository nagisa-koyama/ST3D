"""Are riders labelled twice (as a pedestrian box beside the bicycle box)? CPU only, reads the raw annotation tables.

`bicycle -> Cyclist` double-counts a rider only if the dataset gives the rider an own pedestrian box. This counts, per
two-wheeler class and rider status, how often a pedestrian box centre falls inside the two-wheeler's BEV footprint
(enlarged by --margin metres), and the box heights: a box that includes its rider is about a person's height.
Result (2026-12-25, job 43186): no double count in nuScenes, PandaSet or Lyft; ridden boxes include the rider
(experiments_md T13; corrects 20260920_04 §3).

    python analysis/rider_label_check.py --out <file.json> [--margin 0.2]
"""
import argparse
import glob
import gzip
import json
import os
import pickle

import numpy as np

NUS = '/storage/nuscenes_full_v_1_0/v1.0-trainval/v1.0-trainval'
LYFT = '/storage/level5-3d-object-detection/trainval/data'
PANDA = '/storage/pandaset/dataset'


def inside_bev(centres, box, margin):
    """centres (n, 2); box = x, y, length, width, yaw. True where a centre lies in the footprint grown by margin."""
    d = np.asarray(centres, dtype=float).reshape(-1, 2) - np.asarray(box[:2], dtype=float)
    c, s = np.cos(box[4]), np.sin(box[4])
    along, across = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    return (np.abs(along) <= box[2] / 2 + margin) & (np.abs(across) <= box[3] / 2 + margin)


def summarise(rows):
    """rows of (key, height, has pedestrian inside) -> per key: count, share with a pedestrian inside, height quantiles."""
    out = {}
    for key in sorted({r[0] for r in rows}):
        h = np.array([r[1] for r in rows if r[0] == key])
        p = np.array([r[2] for r in rows if r[0] == key])
        out[key] = dict(boxes=int(len(h)), pedestrian_inside=int(p.sum()), share=round(float(p.mean()), 4),
                        height_p10_p50_p90=[round(float(x), 3) for x in np.percentile(h, [10, 50, 90])])
    return out


def rows_of_frames(frames, margin):
    """frames: iterable of (two-wheelers [(key, x, y, l, w, yaw, h)], pedestrian centres [(x, y)])."""
    rows = []
    for bikes, peds in frames:
        for key, x, y, l, w, yaw, h in bikes:
            hit = bool(len(peds)) and bool(inside_bev(peds, (x, y, l, w, yaw), margin).any())
            rows.append((key, h, hit))
    return rows


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def nuscenes_format(root):
    load = lambda n: json.load(open(os.path.join(root, n + '.json')))
    cat = {c['token']: c['name'] for c in load('category')}
    inst = {i['token']: cat[i['category_token']] for i in load('instance')}
    att = {a['token']: a['name'] for a in load('attribute')}
    frames = {}
    for a in load('sample_annotation'):
        name = inst[a['instance_token']]
        low = name.lower()
        bikes, peds = frames.setdefault(a['sample_token'], ([], []))
        x, y = a['translation'][:2]
        w, l, h = a['size']
        if 'rack' not in low and ('bicycle' in low or 'motorcycle' in low):
            names = [att[t] for t in a['attribute_tokens']]
            status = next((n for n in names if 'rider' in n), None) or (   # Lyft has no rider attribute, only actions
                'parked' if any(n.endswith('_parked') for n in names) else 'no rider attribute, not parked')
            bikes.append((f'{name} | {status}', x, y, l, w, yaw_of(a['rotation']), h))
        elif 'pedestrian' in low:
            peds.append((x, y))
    return frames.values()


def pandaset():
    for f in sorted(glob.glob(f'{PANDA}/*/annotations/cuboids/*.pkl.gz')):
        with gzip.open(f, 'rb') as fh:
            d = pickle.load(fh)
        d = d[d['cuboids.sensor_id'] != 1]   # the Pandar64 view; an object in both sensors' overlap has two cuboids
        lab = d['label'].astype(str).to_numpy()
        rider = d['attributes.rider_status'].astype(str).to_numpy() if 'attributes.rider_status' in d else None
        xy = d[['position.x', 'position.y']].to_numpy(float)
        dim = d[['dimensions.x', 'dimensions.y', 'dimensions.z']].to_numpy(float)   # width, length, height
        yaw = d['yaw'].to_numpy(float) + np.pi / 2                                 # the length runs along the box's y
        bikes = [(f'{lab[i]} | {rider[i] if rider is not None else "no rider attribute"}', *xy[i], dim[i, 1], dim[i, 0],
                  yaw[i], dim[i, 2]) for i in range(len(lab)) if lab[i] in ('Bicycle', 'Motorcycle', 'Motorized Scooter')]
        peds = [tuple(xy[i]) for i in range(len(lab)) if lab[i].startswith('Pedestrian')]
        yield bikes, peds


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=0.2)
    args = ap.parse_args()
    res = {'margin_m': args.margin}
    for name, get in (('nuscenes', lambda: nuscenes_format(NUS)), ('pandaset', pandaset),
                      ('lyft', lambda: nuscenes_format(LYFT))):
        res[name] = summarise(rows_of_frames(get(), args.margin))
        print(name, json.dumps(res[name], indent=1), flush=True)
    json.dump(res, open(args.out, 'w'), indent=1)
