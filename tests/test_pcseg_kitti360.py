"""KITTI-360: per-scan labels from the accumulated clouds (tools/analysis/pcseg_kitti360_labels.py) and the reader
(pcseg/kitti360_seg.py), on a synthetic drive in the documented file formats (experiments_md episodes/20261231_03). The data set is not
on disk, so nothing here shows that the real files follow the documentation: run `extract --max_scans` first when they arrive.

The drive: a car on a curve at 10 m per second passes a wall and poles and is overtaken by another car. The LiDAR turns clockwise
seen from above and passes its forward direction at the time of the pose, so each point is measured from the pose of its own moment."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'tools' / 'analysis', ROOT / 'tools', ROOT):
    sys.path.insert(0, str(p))

import pcseg_kitti360_labels as rec  # noqa: E402
from pcseg import IGNORE, kitti360_seg  # noqa: E402

DRIVE = '2013_05_28_drive_0003_sync'
ROAD, BUILDING, POLE, CAR = 7, 11, 17, 26
N = 10
NO_POSE = 7                                                                  # a frame without a pose, as where the car stands


def _pose(t):
    """IMU -> world at time t (frames): 1 m and 0.03 rad per frame."""
    a = 0.03 * t
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[:3, 3] = [np.sin(a) / 0.03, (1 - np.cos(a)) / 0.03, 0.9]
    return m


def _calibration():
    """cam0 -> velodyne and cam0 -> IMU, both far from the identity; the velodyne is 1.7 m above the ground, pitched."""
    from scipy.spatial.transform import Rotation
    cam_velo, cam_pose = np.eye(4), np.eye(4)
    cam_velo[:3, :3] = Rotation.from_euler('xyz', [-1.55, 0.02, -1.58]).as_matrix()
    cam_velo[:3, 3] = [0.27, 0.05, -0.08]
    velo_pose = np.eye(4)
    velo_pose[:3, :3] = Rotation.from_euler('xyz', [0.01, 0.04, 0.02]).as_matrix()
    velo_pose[:3, 3] = [0.8, 0.3, 0.8]
    cam_pose = velo_pose @ cam_velo
    return cam_velo, cam_pose, velo_pose


def _measure(world, velo_pose, frame):
    """What the turning LiDAR stores for world points, seen at the moment its beam points at them; and which points that defines:
    straight behind the car, where a rotation ends and the next begins, a point may be passed twice or never."""
    s = np.zeros(len(world))
    for _ in range(30):
        inv = np.linalg.inv(np.stack([_pose(frame - x) @ velo_pose for x in s]))
        p = np.einsum('nij,nj->ni', inv[:, :3, :3], world) + inv[:, :3, 3]
        last, s = s, np.arctan2(p[:, 1], p[:, 0]) / (2 * np.pi)              # clockwise: +180 degrees comes half a turn early
    return p, np.abs(s - last) < 1e-9


def _other_car(frame):
    """Roof and sides of the overtaking car: 3 m per frame along world x, 4 m to the left of the start."""
    x, y, z = np.meshgrid(np.arange(-2, 2, 0.2), np.arange(-0.8, 0.9, 0.2), [0.02, 0.6, 1.4], indexing='ij')
    return np.stack([x, y, z], -1).reshape(-1, 3) + [3.0 * frame - 8, 4.0, 0]


def _static():
    x, y = np.meshgrid(np.arange(-20, 30, 0.4), np.arange(-6, 8, 0.4), indexing='ij')
    road = np.stack([x, y, 0 * x], -1).reshape(-1, 3)
    x, z = np.meshgrid(np.arange(-20, 30, 0.4), np.arange(0.4, 5, 0.4), indexing='ij')
    wall = np.stack([x, 0 * x + 9.0, z], -1).reshape(-1, 3)
    pole = np.stack([np.repeat([-10., 5., 20.], 20), np.full(60, -7.0), np.tile(np.arange(0.4, 4.4, 0.2), 3)], -1)
    return np.concatenate([road, wall, pole]), np.repeat([ROAD, BUILDING, POLE], [len(road), len(wall), len(pole)])


def _write_ply(path, xyz, sem, ts=None, names=('semantic', 'instance')):
    fields = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'), (names[0], '<i4'),
              (names[1], '<i4'), ('visible', 'u1')] + ([('timestamp', '<i4')] if ts is not None else []) + [('confidence', '<f4')]
    c = np.zeros(len(xyz), dtype=fields)
    c['x'], c['y'], c['z'] = xyz.T
    c[names[0]], c[names[1]] = sem, np.asarray(sem) * 1000 + 1
    if ts is not None:
        c['timestamp'] = ts
    word = {'<f4': 'float', '<i4': 'int', 'u1': 'uchar', '|u1': 'uchar'}
    head = ['ply', 'format binary_little_endian 1.0', 'comment test', 'element vertex %d' % len(c)]
    head += ['property %s %s' % (word[t], n) for n, t in fields] + ['end_header', '']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write('\n'.join(head).encode() + c.tobytes())


@pytest.fixture(scope='module')
def drive(tmp_path_factory):
    root = str(tmp_path_factory.mktemp('k360'))
    cam_velo, cam_pose, velo_pose = _calibration()
    os.makedirs(root + '/calibration')
    row = lambda m: ' '.join('%.12g' % v for v in m[:3].reshape(-1))  # noqa: E731
    with open(root + '/calibration/calib_cam_to_velo.txt', 'w') as f:
        f.write(row(cam_velo) + '\n')
    with open(root + '/calibration/calib_cam_to_pose.txt', 'w') as f:
        f.write('image_00: %s\nimage_01: %s\n' % (row(cam_pose), row(np.eye(4))))
    os.makedirs(root + '/data_poses/' + DRIVE)
    with open('%s/data_poses/%s/poses.txt' % (root, DRIVE), 'w') as f:
        f.writelines('%d %s\n' % (k, row(_pose(k))) for k in range(N) if k != NO_POSE)
    static, sem = _static()
    base = '%s/data_3d_semantics/train' % root
    wins = {'0000000000_0000000005.ply': (static[:, 0] < 12, range(6)), '0000000004_0000000009.ply': (static[:, 0] > 8, range(4, N))}
    for name, (m, frames) in wins.items():
        _write_ply('%s/%s/static/%s' % (base, DRIVE, name), static[m], sem[m], names=('semanticID', 'instanceID'))
        cars = [_other_car(k) for k in frames]
        _write_ply('%s/%s/dynamic/%s' % (base, DRIVE, name), np.concatenate(cars), np.full(sum(map(len, cars)), CAR),
                   ts=np.repeat(list(frames), [len(c) for c in cars]))
    for s, name in zip(('train', 'val'), wins):
        with open('%s/2013_05_28_drive_%s.txt' % (base, s), 'w') as f:
            f.write('data_3d_semantics/train/%s/static/%s\n' % (DRIVE, name))
    truth = {}
    os.makedirs(os.path.dirname(kitti360_seg.scan_file(root, DRIVE, 0)))
    for k in range(N):
        far = np.array([[_pose(k)[0, 3] + 3, 3.0, 7.0]])                     # nothing annotated within the search radius
        world = np.concatenate([static, _other_car(k), far])
        keep = np.linalg.norm(world[:, :2] - _pose(k)[:2, 3], axis=1) < 25
        keep &= np.linalg.norm(world[:, :2] - _pose(k)[:2, 3], axis=1) > 2.5
        label = np.concatenate([sem, np.full(len(_other_car(k)), CAR), [0]])[keep]
        raw, seen = _measure(world[keep], velo_pose, k)
        assert (~seen).mean() < 0.02 and seen[-1]
        raw = np.concatenate([raw, np.linspace(0, 1, len(raw))[:, None]], 1).astype(np.float32)[seen]
        raw.tofile(kitti360_seg.scan_file(root, DRIVE, k))
        truth[k] = world[keep][seen], label[seen]
    out = root + '/labels'
    rec.main(['extract', '--root', root, '--out', out, '--workers', '1'])
    rec.main(['index', '--root', root, '--out', out])
    return root, out, truth, velo_pose


def _cfg(drive, **over):
    root, out = drive[:2]
    return dict(dict(ROOT=root, LABEL_ROOT=out, INDEX=out + '/index_v1.json', SPLIT='train', MAX_LABEL_DIST=0.1,
                     SHIFT_COOR=[0.0, 0.0, 1.7], CLASS_MAP='kitti360_18', GRID_SIZE=0.05), **over)


def test_the_calibration_and_the_scans_motion(drive):
    root, _, _, velo_pose = drive
    assert np.allclose(rec.load_calibration(root), velo_pose, atol=1e-9)
    poses = rec.load_poses(root, DRIVE)
    assert sorted(poses) == [k for k in range(N) if k != NO_POSE]
    rot, trans = rec.scan_motion(poses, velo_pose, 3)
    assert abs(np.linalg.norm(rot) - 0.03) < 1e-6 and trans[0] < -0.9        # the previous scan was taken behind this one
    assert np.allclose(rec.scan_motion(poses, velo_pose, 0)[0], rot, atol=1e-6)
    r, t = rec.scan_motion(poses, velo_pose, NO_POSE + 1)
    assert np.abs(r).max() < 1e-12 and np.abs(t).max() < 1e-12


def test_deskew_puts_the_points_where_they_are(drive):
    """Raw scans of the moving LiDAR are off by up to half the motion of a rotation; after the correction by about a
    centimetre, because the official formula turns and moves a point by the same share instead of along the curve."""
    root, _, truth, velo_pose = drive
    poses = rec.load_poses(root, DRIVE)
    for k in (0, 3, 6):
        raw = kitti360_seg.read_points(root, DRIVE, k)[:, :3]
        to_world = poses[k] @ velo_pose
        err = [np.linalg.norm(p @ to_world[:3, :3].T + to_world[:3, 3] - truth[k][0], axis=1)
               for p in (raw, kitti360_seg.deskew(raw, *rec.scan_motion(poses, velo_pose, k)))]
        assert err[0].max() > 0.4 and err[1].max() < 0.02, (k, err[0].max(), err[1].max())


def test_deskew_is_the_official_formula():
    """utils.cpp CurlVelodyneData, point by point: s = 0.5 atan2(y, x) / pi, rotate by the vector s r, add s t."""
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(0)
    p, r, t = rng.normal(0, 20, (200, 3)), np.array([0.01, -0.02, 0.06]), np.array([-1.2, 0.1, 0.02])
    want = [Rotation.from_rotvec(0.5 * np.arctan2(y, x) / np.pi * r).apply([x, y, z]) + 0.5 * np.arctan2(y, x) / np.pi * t
            for x, y, z in p]
    assert np.abs(kitti360_seg.deskew(p, r, t) - want).max() < 1e-9
    assert np.array_equal(kitti360_seg.deskew(p, np.zeros(3), np.zeros(3)), p)


def test_every_point_takes_its_own_label(drive):
    root, out, truth, _ = drive
    for k in range(N):
        path = os.path.join(out, DRIVE, '%010d.npz' % k)
        assert os.path.exists(path) == (k != NO_POSE)
        if k in (NO_POSE, NO_POSE + 1):                                      # after a gap the official code assumes no motion
            continue
        sem, mm, _ = kitti360_seg.read_labels(out, DRIVE, k)
        world, label = truth[k]
        assert mm[-1] == kitti360_seg.NO_NEIGHBOUR and sem[-1] == 0 and mm[:-1].max() < 30
        # A point of the car lies 2 cm above the road's: the nearest one decides, so allow the few that swap.
        assert (sem == label).mean() > 0.995, (k, (sem == label).mean())
        with np.load(path) as z:
            assert set(np.unique(z['inst'][:-1])) <= {1000 * c + 1 for c in (ROAD, BUILDING, POLE, CAR)}


def test_the_track_of_a_moving_car_stays_road(drive):
    """Road points where the other car was at ANOTHER time: labelled road here, and car if the timestamps are ignored."""
    root, out, truth, _ = drive
    k = 5
    world, label = truth[k]
    path = np.concatenate([_other_car(j) for j in range(N) if j != k])
    on_path = (np.abs(world[:, None, :2] - path[None, :, :2]).max(-1).min(1) < 0.1) & (label == ROAD)
    on_path &= np.abs(world[:, 0] - (3.0 * k - 8)) > 2.5                       # not under the car now
    sem, _, _ = kitti360_seg.read_labels(out, DRIVE, k)
    assert on_path.sum() > 30 and (sem[on_path] == ROAD).all()
    stat, s = _static()
    dyn = np.concatenate([_other_car(j) + [0, 0, -0.02] for j in range(N)])
    args = (stat + [0, 0, 0.01], s, s), (dyn, np.full(len(dyn), CAR), np.full(len(dyn), CAR))
    mixed = rec.label_scan(world, k, args[0], args[1] + (np.full(len(dyn), k),))[0]
    assert (mixed[on_path] == CAR).mean() > 0.2                                # the published tool's behaviour


def test_index_keeps_val_windows_out_of_training(drive):
    d = json.load(open(drive[1] + '/index_v1.json'))
    assert d['splits']['train'] == {DRIVE: [0, 1, 2, 3]}                       # 4 and 5 lie in the val window as well
    assert d['splits']['val'] == {DRIVE: [6, 8, 9]}


def test_reader(drive):
    ds = kitti360_seg.Kitti360Seg(_cfg(drive), False)
    names = ds.class_map.names
    assert ds.unlabelled_points and [ds.load(i)[3] for i in range(4)] == ['k360/0003/%010d' % k for k in range(4)]
    coord, strength, label, _ = ds.load(2)
    raw = kitti360_seg.read_points(drive[0], DRIVE, 2)
    assert np.allclose(coord, raw[:, :3] + [0, 0, 1.7], atol=1e-5) and np.array_equal(strength, raw[:, 3:])
    assert label[-1] == IGNORE and set(np.unique(label)) == {IGNORE} | {names.index(n) for n in ('road', 'building', 'pole', 'car')}
    assert np.abs(coord[label == names.index('road'), 2]).max() < 1.6 and coord[label == names.index('building'), 2].max() > 3
    turned = kitti360_seg.Kitti360Seg(_cfg(drive, DESKEW=True), False).load(2)[0]
    assert 0.3 < np.linalg.norm(turned - coord, axis=1).max() < 0.7
    strict = kitti360_seg.Kitti360Seg(_cfg(drive, MAX_LABEL_DIST=0.003), False).load(2)[2]
    _, mm, _ = kitti360_seg.read_labels(drive[1], DRIVE, 2)
    assert np.array_equal(strict == IGNORE, mm > 3)
    s = ds[0]
    assert s['feat'].shape[1] == 4 and len(s['inverse']) == len(s['origin_segment'])


@pytest.mark.parametrize('over, err', [({'MAX_LABEL_DIST': 0}, ValueError), ({'MAX_LABEL_DIST': 70}, ValueError),
                                       ({'FACTOR_OPS': {'CONE': {}}}, NotImplementedError), ({'FRAME_STEP': -1}, ValueError)])
def test_reader_refuses(drive, over, err):
    with pytest.raises(err):
        kitti360_seg.Kitti360Seg(_cfg(drive, **over), False)


def test_reader_refuses_labels_of_another_scan(drive, tmp_path):
    ds = kitti360_seg.Kitti360Seg(_cfg(drive), False)
    os.makedirs(tmp_path / DRIVE)
    with np.load(os.path.join(drive[1], DRIVE, '%010d.npz' % 0)) as z:
        np.savez(tmp_path / DRIVE / ('%010d.npz' % 0), sem=z['sem'][:-1], dist=z['dist'][:-1], motion=z['motion'])
    ds.label_root = str(tmp_path)
    with pytest.raises(ValueError, match='points'):
        ds.load(0)


def test_the_training_script_builds_it(drive):
    import train_seg
    from easydict import EasyDict
    c = EasyDict(DATA=dict(_cfg(drive), NAME='Kitti360Seg', AUG=None, EXPECT_SEQUENCES={'train': 1, 'val': 1}))
    sets = train_seg.build_datasets(c)
    assert len(sets['train']) == 4 and len(sets['val']) == 3 and len(train_seg.build_stats_dataset(c)) == 4


def test_ply_reader_refuses_what_it_does_not_understand(tmp_path):
    p = str(tmp_path / 'a.ply')
    _write_ply(p, np.zeros((3, 3)), [7, 7, 7])
    xyz, sem, inst, ts = rec.annotated(p)
    assert xyz.shape == (3, 3) and sem.tolist() == [7] * 3 and inst.tolist() == [7001] * 3 and ts is None
    b = open(p, 'rb').read()
    for bad, match in ((b.replace(b'binary_little_endian', b'ascii'), 'format'), (b.replace(b'vertex 3', b'vertex 4'), 'vertices'),
                       (b.replace(b'element vertex 3', b'element vertex 3\nelement face 1'), 'element'), (b'x' + b, 'no PLY'),
                       (b.replace(b' semantic\n', b' something\n'), 'semantic')):
        open(p, 'wb').write(bad)
        with pytest.raises(ValueError, match=match):
            rec.annotated(p)


def test_semantic_ids_outside_the_table_raise():
    x = np.zeros((1, 3))
    none = (np.zeros((0, 3)),) + (np.zeros(0, np.int64),) * 3
    with pytest.raises(ValueError, match='outside 0..44'):
        rec.label_scan(x, 0, (x, np.array([45]), np.array([0])), none)
