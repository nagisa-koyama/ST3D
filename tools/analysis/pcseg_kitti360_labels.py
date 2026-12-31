"""Per-scan point labels for KITTI-360, which annotates accumulated clouds only (reader: pcseg/kitti360_seg.py). CPU only.

NOT RUN ON THE REAL DATA YET (2026-12-31: not on disk). The geometry is that of the official accumulation (kitti360Scripts
devkits/accumuLaser/src/accumulation.cpp): a raw scan is corrected for the motion of the car during its rotation and moved to the
world frame, where the annotated clouds are. Each point then takes the label of the nearest annotated point:
  - static points of the scan's window and of the windows before and after it (a scan sees beyond its window), and
  - dynamic points of THIS scan only, by their timestamp. The published recovery tool (JulesSanchez/recoverKITTI360label)
    ignores the timestamp, so a car that drove past would label the road points along its path.
Nothing is decided here about how near is near enough: the distance is stored, and the reader applies MAX_LABEL_DIST.

    python3 analysis/pcseg_kitti360_labels.py extract --root <KITTI-360> --workers 8      # one task per drive
    python3 analysis/pcseg_kitti360_labels.py index --root <KITTI-360>

Writes <out>/<drive>/<frame>.npz: sem [N] uint8 (labels.py ids), inst [N] int32 (1000 * id + number within the class),
dist [N] uint16 (mm, 65535 = nothing within the search radius), motion [6]; and index_v1.json. A scan without a pose is skipped,
as in the accumulation (the car stands still there).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pcseg.kitti360_seg import INDEX_VERSION, NO_NEIGHBOUR, deskew, read_points, scan_file  # noqa: E402

OUT = '/home/koyama/data/pcseg/kitti360_labels'
RADIUS = 0.5                                          # m, the published tool's; the reader may cut closer, never farther
PLY_TYPES = {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'uchar': 'u1', 'uint8': 'u1', 'int': '<i4', 'int32': '<i4'}


def read_ply(path):
    """The vertices of a binary little-endian PLY as a structured array."""
    with open(path, 'rb') as f:
        fields, n, line = [], None, f.readline().strip()
        if line != b'ply':
            raise ValueError('%s is no PLY file' % path)
        while line != b'end_header':
            line = f.readline().strip()
            w = line.decode('ascii').split()
            if w[:1] == ['format'] and w[1] != 'binary_little_endian':
                raise ValueError('%s: format %s' % (path, w[1]))
            elif w[:1] == ['element']:
                if w[1] != 'vertex' or n is not None:
                    raise ValueError('%s: element %s' % (path, w[1]))
                n = int(w[2])
            elif w[:1] == ['property']:
                fields.append((w[2], PLY_TYPES[w[1]]))
            elif not line:
                raise ValueError('%s: header without end' % path)
        out = np.fromfile(f, dtype=np.dtype(fields), count=-1)
    if len(out) != n:
        raise ValueError('%s: %d vertices, the header says %d' % (path, len(out), n))
    return out


def column(cloud, *names):
    """The first of `names` the file has: the documentation writes semanticID, the toolkit's own files semantic."""
    for name in names:
        if name in cloud.dtype.names:
            return cloud[name]
    raise ValueError('no property %s in %s' % (' / '.join(names), cloud.dtype.names))


def annotated(path):
    """(xyz [N, 3] float64, semantic [N], instance [N], timestamp [N] or None) of one accumulated cloud."""
    c = read_ply(path)
    ts = c['timestamp'] if 'timestamp' in c.dtype.names else None
    return (np.stack([c['x'], c['y'], c['z']], axis=1).astype(np.float64), column(c, 'semantic', 'semanticID', 'semanticId'),
            column(c, 'instance', 'instanceID', 'instanceId'), ts)


def _rigid(values):
    t = np.eye(4)
    t[:3] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    return t


def load_calibration(root):
    """velodyne -> IMU ("pose") transform: Tr_cam_pose[0] * Tr_cam_velo^-1 (accumulation.cpp LoadTransformations)."""
    with open(os.path.join(root, 'calibration', 'calib_cam_to_velo.txt')) as f:
        cam_velo = _rigid(f.read().split()[:12])
    with open(os.path.join(root, 'calibration', 'calib_cam_to_pose.txt')) as f:
        rows = [line.split() for line in f if line.startswith('image_00')]
    if len(rows) != 1 or len(rows[0]) != 13:
        raise ValueError('calib_cam_to_pose.txt has no row for image_00')
    return _rigid(rows[0][1:]) @ np.linalg.inv(cam_velo)


def load_poses(root, drive):
    """{frame: IMU -> world}."""
    rows = np.atleast_2d(np.loadtxt(os.path.join(root, 'data_poses', drive, 'poses.txt')))
    return {int(r[0]): _rigid(r[1:13]) for r in rows}


def scan_motion(poses, velo_pose, frame):
    """(rotation vector, translation) of CurlParametersFromPoses: the previous scan's pose seen from this one, in the LiDAR's
    frame; zero when the previous frame has no pose."""
    from scipy.spatial.transform import Rotation
    if frame == 0:
        delta = np.linalg.inv(poses[1]) @ poses[0] if 1 in poses else np.eye(4)
    else:
        delta = np.linalg.inv(poses[frame]) @ poses[frame - 1] if frame - 1 in poses else np.eye(4)
    d = np.linalg.inv(velo_pose) @ delta @ velo_pose
    return Rotation.from_matrix(d[:3, :3]).as_rotvec(), d[:3, 3]


def windows(root, drive):
    """[(first frame, last frame, file name)] of the annotated windows of a drive, in order."""
    out = []
    for p in glob.glob(os.path.join(root, 'data_3d_semantics', 'train', drive, 'static', '*.ply')):
        m = re.fullmatch(r'(\d{10})_(\d{10})\.ply', os.path.basename(p))
        if m is None:
            raise ValueError('window name %s' % p)
        out.append((int(m.group(1)), int(m.group(2)), os.path.basename(p)))
    return sorted(out)


def window_lists(root):
    """{'train' / 'val': {(drive, window file name)}} of the official lists."""
    out = {}
    for s in ('train', 'val'):
        with open(os.path.join(root, 'data_3d_semantics', 'train', '2013_05_28_drive_%s.txt' % s)) as f:
            rows = [line.strip().split('/') for line in f if line.strip()]
        out[s] = {(r[-3], r[-1]) for r in rows}
    if out['train'] & out['val']:
        raise ValueError('windows in both lists')
    return out


def nearest(tree_xyz, xyz, radius):
    """(index of the nearest point, distance in m; inf where none lies within the radius)."""
    from scipy.spatial import cKDTree
    if len(tree_xyz) == 0:
        return np.zeros(len(xyz), dtype=np.int64), np.full(len(xyz), np.inf)
    d, i = cKDTree(tree_xyz).query(xyz, distance_upper_bound=radius)
    return np.where(np.isfinite(d), i, 0), d


def label_scan(xyz_world, frame, static, dynamic, radius=RADIUS, tree=None):
    """(sem uint8, inst int32, dist uint16 mm). static: (xyz, sem, inst); dynamic: (xyz, sem, inst, timestamp). tree: a
    cKDTree of the static points, when many scans share them."""
    if tree is None:
        i_s, d_s = nearest(static[0], xyz_world, radius)
    else:
        d_s, i_s = tree.query(xyz_world, distance_upper_bound=radius)
        i_s = np.where(np.isfinite(d_s), i_s, 0)
    now = dynamic[3] == frame
    dyn = tuple(a[now] for a in dynamic[:3])
    i_d, d_d = nearest(dyn[0], xyz_world, radius)
    sem, inst, dist = np.zeros(len(xyz_world), np.int64), np.zeros(len(xyz_world), np.int64), np.full(len(xyz_world), np.inf)
    for (_, s, n), i, d in ((static[:3], i_s, d_s), (dyn, i_d, d_d)):
        better = d < dist
        sem[better], inst[better], dist[better] = s[i[better]], n[i[better]], d[better]
    if sem.min(initial=0) < 0 or sem.max(initial=0) > 44:
        raise ValueError('semantic id outside 0..44: %d..%d' % (sem.min(), sem.max()))
    mm = np.where(np.isfinite(dist), np.rint(np.minimum(dist, radius) * 1000), NO_NEIGHBOUR)
    return sem.astype(np.uint8), inst.astype(np.int32), mm.astype(np.uint16)


def do_drive(args):
    from scipy.spatial import cKDTree
    root, out, drive, max_scans = args
    velo_pose, poses, wins = load_calibration(root), load_poses(root, drive), windows(root, drive)
    lists = window_lists(root)
    clouds, rec, t0 = {}, {'drive': drive, 'train': [], 'val': []}, time.time()
    os.makedirs(os.path.join(out, drive), exist_ok=True)

    def cloud(k):
        if k not in clouds:
            base = os.path.join(root, 'data_3d_semantics', 'train', drive)
            dyn = os.path.join(base, 'dynamic', wins[k][2])
            clouds[k] = (annotated(os.path.join(base, 'static', wins[k][2]))[:3],
                         annotated(dyn) if os.path.exists(dyn) else (np.zeros((0, 3)),) + (np.zeros(0, np.int64),) * 3)
            if len(clouds[k][1][0]) and clouds[k][1][3] is None:
                raise ValueError('%s: dynamic points without a timestamp' % dyn)
        return clouds[k]

    done = set()
    for k, (first, last, name) in enumerate(wins):
        split = [s for s in ('train', 'val') if (drive, name) in lists[s]]
        near = [j for j in (k - 1, k, k + 1) if 0 <= j < len(wins)]
        for j in list(clouds):
            if j < k - 1:
                del clouds[j]
        parts = [cloud(j) for j in near]
        static = tuple(np.concatenate([p[0][c] for p in parts]) for c in range(3))
        dynamic = tuple(np.concatenate([p[1][c] for p in parts]) for c in range(4))
        tree = cKDTree(static[0])
        for frame in range(first, last + 1):
            if frame in done or frame not in poses or not os.path.exists(scan_file(root, drive, frame)):
                continue
            if max_scans and len(done) >= max_scans:
                break
            rot, trans = scan_motion(poses, velo_pose, frame)
            to_world = poses[frame] @ velo_pose
            xyz = deskew(read_points(root, drive, frame)[:, :3], rot, trans) @ to_world[:3, :3].T + to_world[:3, 3]
            sem, inst, mm = label_scan(xyz, frame, static, dynamic, tree=tree)
            tmp = os.path.join(out, drive, '.%010d.tmp.npz' % frame)
            np.savez_compressed(tmp, sem=sem, inst=inst, dist=mm, motion=np.concatenate([rot, trans]))
            os.replace(tmp, os.path.join(out, drive, '%010d.npz' % frame))
            done.add(frame)
            # Windows overlap by 10 m. A scan of the overlap belongs to the earlier window; if either window is a val window it
            # is no training scan.
            held = any(a <= frame <= b and (drive, n) in lists['val'] for a, b, n in wins)
            if split == ['val'] or (split == ['train'] and not held):
                rec[split[0]].append(frame)
    rec['seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(out, drive, 'summary.json'), 'w') as f:
        json.dump(rec, f)
    return rec


def extract(a):
    drives = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.root, 'data_3d_semantics', 'train', '2013_*'))
                    if os.path.isdir(p))
    print('%d drives, %d workers, to %s' % (len(drives), a.workers, a.out), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(do_drive, [(a.root, a.out, d, a.max_scans) for d in drives]):
            print('%s: %d train and %d val scans, %.0f s' % (r['drive'], len(r['train']), len(r['val']), r['seconds']), flush=True)


def index(a):
    out = {'version': INDEX_VERSION, 'splits': {'train': {}, 'val': {}}}
    for p in sorted(glob.glob(os.path.join(a.out, '*', 'summary.json'))):
        r = json.load(open(p))
        for s in out['splits']:
            if r[s]:
                out['splits'][s][r['drive']] = sorted(r[s])
    with open(os.path.join(a.out, 'index_v1.json'), 'w') as f:
        json.dump(out, f)
    print({s: sum(len(v) for v in d.values()) for s, d in out['splits'].items()})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('extract', 'index'))
    p.add_argument('--root', required=True)
    p.add_argument('--out', default=OUT)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max_scans', type=int, default=0, help='per drive, for a first look')
    a = p.parse_args(argv)
    return extract(a) if a.what == 'extract' else index(a)


if __name__ == '__main__':
    main()
