"""Waymo's point labels as small files beside the detection paper's clouds (experiments_md 20261231_02 §4.13; the reader is
pcseg/waymo_seg.py). CPU only, no tensorflow.

The clouds of waymo_processed_data hold, per frame, the FIRST return of the five LiDARs in name order, the TOP one first, each
in the row-major order of its range image. Waymo labels the TOP LiDAR only, on about every fifth frame, as an image beside the
range image. So the labels of the valid pixels, in the same order, are the labels of the first points of the stored cloud, and
no cloud is written a second time. A frame is written only if this was checked against the stored cloud: the number of TOP
points equals the info's, and intensity, elongation and the no-label-zone flag of every TOP point are bit-equal.

    python3 analysis/pcseg_waymo_labels.py extract --shard 0 --nshards 2 --workers 8
    python3 analysis/pcseg_waymo_labels.py index          # after every shard: checks the census's frame counts

Writes <out>/<segment>/<frame>.npz: sem [n_top] uint8 (Segmentation.Type 0..22), inst [n_top] uint16 (0 = none), and
n = [n_top, points of the stored file]; per segment a summary.json; and index_v1.json with the labelled frames of each split.
The raw instance image holds -1 on classes without instances (road, building, pole, bicycle, ...) and 0 on some undefined
points; both are stored as 0. The labels of the SECOND return are not kept: the stored clouds hold the first return only.
"""
import argparse
import glob
import json
import os
import pickle
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcseg_waymo_seg_census import LASER, N_CLASSES, _ffields, _range_image, matrix  # noqa: E402

ROOT = '/home/koyama/data/waymo_open_dataset_v_1_4_0'
OUT = '/home/koyama/data/pcseg/waymo_labels'
SPLITS = {'training': 'train', 'validation': 'val'}
EXPECTED = {'train': (798, 23691), 'val': (202, 5976)}         # segments, labelled frames (census, 20261116_01 O3)


def labelled_frames(path):
    """Yields (frame index, segmentation image [H, W, 2], range image [H, W, 4]) of the TOP LiDAR's first return, for the
    frames that have labels. Seeks past everything else."""
    size, k = os.path.getsize(path), 0
    with open(path, 'rb', buffering=1 << 16) as f:
        while f.tell() < size:
            hdr = f.read(12)
            if len(hdr) < 12:
                raise ValueError('%s: truncated record %d' % (path, k))
            start = f.tell()
            end = start + struct.unpack('<Q', hdr[:8])[0]
            for fn, wt, v in _ffields(f, end):
                if fn != 5 or wt != 2:                                         # Frame.lasers
                    continue
                name = span = None
                for f2, w2, v2 in _ffields(f, v[0] + v[1]):
                    if f2 == 1 and w2 == 0:
                        name = v2
                    elif f2 == 2 and w2 == 2:                                  # ri_return1
                        span = v2
                if LASER.get(name) != 'TOP' or span is None:
                    continue
                here = f.tell()
                f.seek(span[0])
                seg_len, seg, ri = _range_image(f, span, True)
                f.seek(here)
                if seg_len:
                    yield k, matrix(zlib.decompress(seg), 'i'), matrix(zlib.decompress(ri), 'f')
            f.seek(end + 4)
            k += 1


def frame_labels(seg, ri, cloud, n_info):
    """(sem uint8, inst uint16) of the first points of `cloud` [N, 6] (x, y, z, intensity, elongation, NLZ), or raises."""
    if seg.shape[:2] != ri.shape[:2] or seg.shape[2] != 2:
        raise ValueError('segmentation image %s beside a range image %s' % (seg.shape, ri.shape))
    valid = ri[..., 0] > 0
    n = int(valid.sum())
    if n != int(n_info) or n > len(cloud):
        raise ValueError('%d valid TOP pixels, the info says %d, the file holds %d points' % (n, n_info, len(cloud)))
    if not np.array_equal(cloud[:n, 3:6], ri[valid][:, 1:4]):
        raise ValueError('intensity, elongation or NLZ of the stored TOP points differ from the range image')
    inst, sem = seg[..., 0][valid], seg[..., 1][valid]                         # (instance id, semantic class)
    if n and (sem.min() < 0 or sem.max() >= N_CLASSES or inst.min() < -1 or inst.max() > np.iinfo(np.uint16).max):
        raise ValueError('labels outside the enum: class %d..%d, instance %d..%d' % (sem.min(), sem.max(), inst.min(), inst.max()))
    return sem.astype(np.uint8), np.maximum(inst, 0).astype(np.uint16)


def do_segment(args):
    path, clouds, out = args
    seq = os.path.basename(path)[:-len('.tfrecord')]
    split = SPLITS[os.path.basename(os.path.dirname(path))]
    dst = os.path.join(out, seq)
    done = os.path.join(dst, 'summary.json')
    if os.path.exists(done):
        return json.load(open(done))
    try:
        t0 = time.time()
        os.makedirs(dst, exist_ok=True)
        with open(os.path.join(clouds, seq, seq + '.pkl'), 'rb') as f:
            infos = {i['point_cloud']['sample_idx']: i for i in pickle.load(f)}
        frames, points, hist = [], [], []
        for k, seg, ri in labelled_frames(path):
            cloud = np.load(os.path.join(clouds, seq, '%04d.npy' % k))
            sem, inst = frame_labels(seg, ri, cloud, infos[k]['num_points_of_each_lidar'][0])
            tmp = os.path.join(dst, '.%04d.tmp.npz' % k)
            np.savez_compressed(tmp, sem=sem, inst=inst, n=np.array([len(sem), len(cloud)], dtype=np.int64))
            os.replace(tmp, os.path.join(dst, '%04d.npz' % k))
            frames.append(k)
            points.append([len(sem), len(cloud)])
            hist.append(np.bincount(sem, minlength=N_CLASSES).tolist())
        rec = {'segment': seq, 'split': split, 'frames': frames, 'points': points, 'classes': hist, 'error': None,
               'seconds': round(time.time() - t0, 1)}
        with open(done + '.tmp', 'w') as f:
            json.dump(rec, f)
        os.replace(done + '.tmp', done)
        return rec
    except Exception as e:                                                     # the run goes on; index() refuses the split
        return {'segment': seq, 'split': split, 'error': '%s: %s' % (type(e).__name__, e)}


def extract(a):
    files = sorted(p for s in SPLITS for p in glob.glob(os.path.join(a.root, 'individual_files', s, '*.tfrecord')))
    files = files[a.shard::a.nshards][:a.max_files or None]
    clouds = os.path.join(a.root, 'pcdet_structure', 'waymo_processed_data')
    print('%d segments (shard %d of %d), %d workers, to %s' % (len(files), a.shard, a.nshards, a.workers, a.out), flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(do_segment, [(p, clouds, a.out) for p in files])):
            bad += r['error'] is not None
            if r['error'] or (i + 1) % 25 == 0 or i + 1 == len(files):
                print('[%4d/%d] %s %s (%.0f s)' % (i + 1, len(files), r['segment'][:40], r['error'] or 'ok', time.time() - t0), flush=True)
    print('finished: %d segments, %d with an error' % (len(files), bad), flush=True)
    return 1 if bad else 0


def index(a):
    out = {'version': 1, 'source': 'Waymo v1.4.0, first return of the TOP LiDAR', 'splits': {s: {} for s in EXPECTED}}
    for p in sorted(glob.glob(os.path.join(a.out, '*', 'summary.json'))):
        r = json.load(open(p))
        out['splits'][r['split']][r['segment']] = r['frames']
    for s, (n_seg, n_frames) in EXPECTED.items():
        got = (len(out['splits'][s]), sum(len(v) for v in out['splits'][s].values()))
        if got != (n_seg, n_frames):
            raise ValueError('%s: %d segments and %d labelled frames, the census counted %d and %d' % ((s,) + got + (n_seg, n_frames)))
    path = os.path.join(a.out, 'index_v1.json')
    if os.path.exists(path):
        raise ValueError('%s exists' % path)
    with open(path, 'w') as f:
        json.dump(out, f)
    print('wrote %s' % path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('extract', 'index'))
    p.add_argument('--root', default=ROOT)
    p.add_argument('--out', default=OUT)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshards', type=int, default=1)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max_files', type=int, default=0)
    a = p.parse_args(argv)
    return extract(a) if a.what == 'extract' else index(a)


if __name__ == '__main__':
    sys.exit(main())
