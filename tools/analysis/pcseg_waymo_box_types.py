"""The types of Waymo's Vehicle boxes for W->N, from Waymo's point labels and object IDs (the rule and the limits of its use:
pcseg/waymo_box_types.py; experiments_md episodes/20270101_01). CPU only. TRAIN split only: there is no option for another one.

    python3 analysis/pcseg_waymo_box_types.py --workers 2 [--segments 8]      # a smoke: that many segments, evenly spaced
    python3 analysis/pcseg_waymo_box_types.py --report <file>                 # what a file holds

Writes <out>/w2n_train.pkl: {'header', 'segments': {segment: {'frames': {frame: {'type', 'sure'}}, 'objects': {id: (code, sure, frames that
voted, boxes, boxes that hold a point)}}}}. 'type' is a uint8 code per annotated box of the frame in the stored order (0 no type, 255 no Vehicle box), 'sure' the
share, in percent, of the object's vehicle points that agree. All frames of a segment are there, the ones without point labels as well.
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pcseg import waymo_box_types as wt, waymo_seg  # noqa: E402

ROOT = '/home/koyama/data/waymo_open_dataset_v_1_4_0/pcdet_structure/waymo_processed_data'
LABELS = '/home/koyama/data/pcseg/waymo_labels'
OUT = '/home/koyama/data/pcseg/waymo_box_types/v1'


def segment_types(args):
    root, label_root, segment, labelled = args
    with open(os.path.join(root, segment, segment + '.pkl'), 'rb') as f:
        infos = pickle.load(f)
    labelled, seen = set(labelled), defaultdict(lambda: ([], []))
    for info in infos:
        k, a = int(info['point_cloud']['sample_idx']), info['annos']
        if k not in labelled:
            continue
        labelled.discard(k)
        v = np.flatnonzero(np.asarray(a['name']) == 'Vehicle')
        points, rows = waymo_seg.read_points(root, label_root, segment, k, 'top')
        raw = waymo_seg.read_labels(label_root, segment, k)[rows]
        for j, n, by in zip(v, *wt.frame_counts(points[:, :3], raw, np.asarray(a['gt_boxes_lidar'])[v])):
            seen[a['obj_ids'][j]][0].append(n)
            seen[a['obj_ids'][j]][1].append(by)
    if labelled:
        raise ValueError('%s: labelled frames without annotations: %s' % (segment, sorted(labelled)[:5]))
    objects = {o: wt.object_type(*x) for o, x in seen.items()}
    boxes, hit, frames = Counter(), Counter(), {}
    for info in infos:
        a = info['annos']
        code = np.full(len(a['name']), wt.NOT_VEHICLE, dtype=np.uint8)
        sure = np.zeros(len(code), dtype=np.uint8)
        for j in np.flatnonzero(np.asarray(a['name']) == 'Vehicle'):
            t, share, _ = objects.get(a['obj_ids'][j], (wt.UNTYPED, 0.0, 0))
            code[j], sure[j] = t, round(100 * share)
            boxes[a['obj_ids'][j]] += 1
            hit[a['obj_ids'][j]] += int(a['num_points_in_gt'][j] > 0)
        frames[int(info['point_cloud']['sample_idx'])] = {'type': code, 'sure': sure}
    return segment, {'frames': frames, 'objects': {str(o): objects.get(o, (wt.UNTYPED, 0.0, 0)) + (n, hit[o]) for o, n in boxes.items()}}


def report(d):
    """Counts of the SOURCE's own boxes: nothing of nuScenes is read."""
    name = dict(enumerate(('no type',) + wt.TYPES))
    objects = [o for s in d['segments'].values() for o in s['objects'].values()]
    n_box, n_hit = Counter(), Counter()
    for code, _, _, n, h in objects:
        n_box[code] += n
        n_hit[code] += h
    total, hit = sum(n_box.values()), max(sum(n_hit.values()), 1)
    print('%s, %s, split %s: %d segments, %d frames, %d Vehicle objects, %d boxes' % (
        d['header']['pair'], d['header']['source'], d['header']['split'], len(d['segments']),
        sum(len(s['frames']) for s in d['segments'].values()), len(objects), total))
    print('  with a type: %.1f %% of the boxes that hold a point, %.1f %% of all' % (100 * (1 - n_hit[wt.UNTYPED] / hit), 100 * (1 - n_box[wt.UNTYPED] / max(total, 1))))
    for code in sorted(n_box, key=lambda c: -n_box[c]):
        own = [o for o in objects if o[0] == code]
        sure = np.array([o[1] for o in own])
        print('  %-14s %6d objects, %8d boxes with a point (%5.2f %%)%s' % (name[code], len(own), n_hit[code], 100 * n_hit[code] / hit,
              '' if code == wt.UNTYPED else '; share of agreeing points under 0.9 in %.1f %% of the objects' % (100 * (sure < 0.9).mean())))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=ROOT)
    p.add_argument('--labels', default=LABELS)
    p.add_argument('--out', default=OUT)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--segments', type=int, default=0)
    p.add_argument('--report', default=None)
    a = p.parse_args(argv)
    if a.report:
        return report(wt.read(a.report))
    with open(os.path.join(a.labels, 'index_v1.json')) as f:
        index = json.load(f)['splits']
    todo = sorted(index[wt.SPLIT])
    if a.segments:
        todo = [todo[i] for i in np.linspace(0, len(todo) - 1, a.segments).round().astype(int)]
    header = dict(wt.make_header(wt.SPLIT, todo, index), smoke=bool(a.segments))
    path = os.path.join(a.out, 'w2n_train%s.pkl' % ('_smoke%d' % a.segments if a.segments else ''))
    if os.path.exists(path):
        raise ValueError('%s exists' % path)
    os.makedirs(a.out, exist_ok=True)
    out = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (s, r) in enumerate(ex.map(segment_types, [(a.root, a.labels, s, index[wt.SPLIT][s]) for s in todo])):
            out[s] = r
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print('[%d/%d]' % (i + 1, len(todo)), flush=True)
    d = {'header': header, 'segments': out}
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(d, f, protocol=4)
    os.replace(path + '.tmp', path)
    print('wrote %s, %.0f MB' % (path, os.path.getsize(path) / 1e6), flush=True)
    report(d)


if __name__ == '__main__':
    main()
