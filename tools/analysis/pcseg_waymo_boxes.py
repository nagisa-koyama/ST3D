"""The boxes of Waymo's frames with point labels, cut from ST3D's info files (3.1 GB for all frames) into one small file per split,
for the multi-task rows (pcseg/multitask/seg_boxes.py WaymoSegBoxes). CPU only. After pcseg_waymo_labels.py index.

    python3 analysis/pcseg_waymo_boxes.py

Writes <out>/boxes_v1_<split>.pkl: the info records of the index's frames, in its order (segments sorted), with the keys that
WaymoDataset.evaluation and the boxes need; the annotations are copied unchanged.
"""
import argparse
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

KEYS = ('point_cloud', 'frame_id', 'num_points_of_each_lidar')
ANNOS = ('name', 'difficulty', 'dimensions', 'location', 'heading_angles', 'num_points_in_gt', 'gt_boxes_lidar')


def segment_records(args):
    root, segment, frames = args
    with open(os.path.join(root, segment, segment + '.pkl'), 'rb') as f:
        infos = {i['point_cloud']['sample_idx']: i for i in pickle.load(f)}
    out = []
    for k in frames:
        info = infos[k]
        n = {len(info['annos'][a]) for a in ANNOS}
        if len(n) != 1:
            raise ValueError('%s: annotation arrays of lengths %s' % (info['frame_id'], sorted(n)))
        out.append(dict({a: info[a] for a in KEYS}, annos={a: info['annos'][a] for a in ANNOS}))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/koyama/data/waymo_open_dataset_v_1_4_0/pcdet_structure/waymo_processed_data')
    p.add_argument('--out', default='/home/koyama/data/pcseg/waymo_labels')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args(argv)
    with open(os.path.join(a.out, 'index_v1.json')) as f:
        splits = json.load(f)['splits']
    for split, index in splits.items():
        path = os.path.join(a.out, 'boxes_v1_%s.pkl' % split)
        if os.path.exists(path):
            raise ValueError('%s exists' % path)
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(segment_records, [(a.root, s, index[s]) for s in sorted(index)]))
        records = [r for part in parts for r in part]
        with open(path + '.tmp', 'wb') as f:
            pickle.dump(records, f, protocol=4)
        os.replace(path + '.tmp', path)
        print('%s: %d frames, %d boxes, %.0f MB' % (split, len(records), sum(len(r['annos']['name']) for r in records),
                                                    os.path.getsize(path) / 1e6), flush=True)


if __name__ == '__main__':
    main()
