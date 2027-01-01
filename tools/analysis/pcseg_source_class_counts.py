"""Points per class over nuScenes' TRAIN split, from the SOURCE's own labels: the class shares TTYD's stage 1 holds the prediction to
(experiments_md episodes/20270101_09 §4). Labels only, no cloud.

    python tools/analysis/pcseg_source_class_counts.py --cfg_file tools/cfgs/pcseg/spunet-nuscenes.yaml --out <json> [--threads 16]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def main():
    import yaml
    from pcseg.class_map import build_class_map
    from pcseg.nuscenes_seg import load_index
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    d = yaml.safe_load(open(a.cfg_file))['DATA']
    cm = build_class_map(d['CLASS_MAP'])
    frames = load_index(d['INDEX'])['train']

    def count(row):
        lab = cm(np.fromfile(os.path.join(d['LIDARSEG_ROOT'], row[2]), dtype=np.uint8))
        return np.bincount(lab[lab >= 0], minlength=cm.num_classes), len(lab)
    with ThreadPoolExecutor(a.threads) as ex:
        out = list(ex.map(count, frames))
    c = sum(o[0] for o in out)
    json.dump({'split': 'train', 'frames': len(frames), 'points': int(sum(o[1] for o in out)),
               'counts': {n: int(v) for n, v in zip(cm.names, c)}}, open(a.out, 'w'), indent=1)
    print('%d frames, %d points, %d of them in a class' % (len(frames), sum(o[1] for o in out), c.sum()))


if __name__ == '__main__':
    main()
