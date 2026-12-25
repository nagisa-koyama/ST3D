"""Are a dataset's LiDAR points compensated for EGO motion within one rotation? (experiments_md T05, 2026-12-25)

Test: the elevation of a laser's returns about the sensor. A point expressed relative to the sensor at its own firing
time (uncompensated) lies on the laser's cone, so its elevation is the laser's inclination at every azimuth and every
speed. A point moved to one reference time (compensated, "de-skewed") is expressed about the sensor at that time,
which the vehicle has moved away from by v * (t_ref - t_fire), so near returns of a low laser change elevation with
azimuth, by more the faster the vehicle drives. Statistic per laser (Lyft's, experiments_md 20261010_07 section 2):
points 3-15 m from the sensor, median elevation in each 10-degree azimuth bin, swing = p95 - p5 of the bin medians;
a frame's value is the median over its four lowest lasers. Compensated data: the swing grows with speed;
uncompensated data: it stays at its standstill value. Label-free; no box is read.

    python analysis/intrasweep_compensation_check.py selftest
    python analysis/intrasweep_compensation_check.py {kitti|semkitti|nuscenes|pandaset} <n_frames> <out.json>
    python analysis/intrasweep_compensation_check.py seam <n_frames> <out.json>   (KITTI seams ahead and behind)
    python analysis/intrasweep_compensation_check.py match <n_max> <out.json>     (KITTI object scans found in odometry)

- kitti: KITTI object TRAINING velodyne (no poses, so no speed): the swing's distribution only.
- semkitti: KITTI odometry sequences 00-10 (SemanticKITTI copy) with poses.txt / times.txt for the speed; the
  same Velodyne HDL-64E and the same KITTI recording as the object data.
  KITTI clouds are stored laser by laser, each laser one rotation from the front (azimuth 0) round to the front.
- nuscenes: LIDAR_TOP keyframes (ring index in column 4), speed from the previous sweep's transform.
- pandaset: Pandar64 (device 0), stored in WORLD coordinates with a firing time t per point. Two ways back to the
  sensor: with the frame's pose for every point (right if the release used one pose per frame) and with the pose
  interpolated at each point's own time (right if it used per-point poses). The way that keeps the rings flat at speed
  is how the release built the cloud. Channels from the ring cache (pandaset_rings v1).
"""
import glob
import json
import os
import sys

import numpy as np

SPEED_BANDS = [(0.0, 0.5), (0.5, 3.0), (3.0, 8.0), (8.0, 100.0)]
R_MIN, R_MAX, BIN_DEG, MIN_PTS, MIN_BINS = 3.0, 15.0, 10.0, 3, 18


def swing(el, az, r):
    """p95 - p5 (deg) of the 10-degree-bin median elevations of one laser's points 3-15 m away; nan if too few bins."""
    m = (r >= R_MIN) & (r <= R_MAX)
    if m.sum() < MIN_PTS * MIN_BINS:
        return np.nan
    b = np.floor(np.mod(az[m], 360.0) / BIN_DEG).astype(int)
    e = el[m]
    med = [np.median(e[b == k]) for k in np.unique(b) if (b == k).sum() >= MIN_PTS]
    if len(med) < MIN_BINS:
        return np.nan
    return float(np.percentile(med, 95) - np.percentile(med, 5))


def angles(q):
    r = np.hypot(q[:, 0], q[:, 1])
    return r, np.degrees(np.arctan2(q[:, 2], r)), np.degrees(np.arctan2(q[:, 1], q[:, 0]))


def frame_swing(q, laser, n_low=4):
    """Median swing over the n_low lasers with the lowest median elevation (points beyond R_MIN)."""
    r, el, az = angles(q)
    meds = {}
    for k in np.unique(laser):
        s = (laser == k) & (r >= R_MIN)
        if s.sum() >= MIN_PTS * MIN_BINS:
            meds[int(k)] = float(np.median(el[s]))
    low = sorted(meds, key=meds.get)[:n_low]
    sw = [swing(el[laser == k], az[laser == k], r[laser == k]) for k in low]
    sw = [x for x in sw if np.isfinite(x)]
    return (float(np.median(sw)) if sw else np.nan), [round(meds[k], 2) for k in low]


def kitti_lasers(p, min_len=100):
    """Laser index of every point of a KITTI cloud (stored laser by laser, each a rotation from azimuth 0 to 360)."""
    a = np.mod(np.degrees(np.arctan2(p[:, 1], p[:, 0])), 360.0)
    cut = np.where(np.diff(a) < -300.0)[0] + 1
    edges = [0] + list(cut) + [len(p)]
    lab = np.empty(len(p), dtype=np.int64)
    k = -1
    for i in range(len(edges) - 1):
        if k < 0 or edges[i + 1] - edges[i] >= min_len:
            k += 1
        lab[edges[i]:edges[i + 1]] = k   # a fragment shorter than min_len joins the laser before it
    return lab, k + 1


def summarize(rows, key='swing'):
    out = {}
    for lo, hi in SPEED_BANDS:
        v = [x[key] for x in rows if x.get('speed') is not None and lo <= x['speed'] < hi and np.isfinite(x[key])]
        if v:
            out['%g-%g m/s' % (lo, hi)] = dict(frames=len(v), median=round(float(np.median(v)), 3),
                                               p10=round(float(np.percentile(v, 10)), 3),
                                               p90=round(float(np.percentile(v, 90)), 3))
    return out


def run_kitti(n):
    files = sorted(glob.glob('/home/koyama/data/kitti/training/velodyne/*.bin'))
    rows, skipped = [], 0
    for f in files[::max(1, len(files) // n)][:n]:
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        lab, nl = kitti_lasers(p)
        if nl != 64:
            skipped += 1
            continue
        s, low = frame_swing(p[:, :3].astype(np.float64), lab)
        rows.append(dict(frame=os.path.basename(f), swing=s, low_el=low))
    v = [x['swing'] for x in rows if np.isfinite(x['swing'])]
    return dict(rows=rows, skipped_not_64_lasers=skipped,
                all_frames=dict(frames=len(v), median=round(float(np.median(v)), 3),
                                p10=round(float(np.percentile(v, 10)), 3), p90=round(float(np.percentile(v, 90)), 3),
                                share_over_1deg=round(float(np.mean(np.array(v) > 1.0)), 3)))


def run_semkitti(n):
    root = '/home/koyama/data/semantic_kitti/dataset/sequences/'
    seqs = ['%02d' % i for i in range(11)]
    per = max(1, n // len(seqs))
    rows, skipped = [], 0
    for sq in seqs:
        d = root + sq + '/'
        if not os.path.exists(d + 'poses.txt'):
            continue
        poses = np.loadtxt(d + 'poses.txt').reshape(-1, 3, 4)
        times = np.loadtxt(d + 'times.txt')
        files = sorted(glob.glob(d + 'velodyne/*.bin'))
        idx = np.linspace(1, len(files) - 1, per).astype(int)
        for i in idx:
            v = np.linalg.norm(poses[i][:, 3] - poses[i - 1][:, 3]) / max(times[i] - times[i - 1], 1e-6)
            p = np.fromfile(files[i], dtype=np.float32).reshape(-1, 4)
            lab, nl = kitti_lasers(p)
            if nl != 64:
                skipped += 1
                continue
            s, low = frame_swing(p[:, :3].astype(np.float64), lab)
            rows.append(dict(frame='%s/%06d' % (sq, i), speed=float(v), swing=s, low_el=low))
    return dict(rows=rows, skipped_not_64_lasers=skipped, by_speed=summarize(rows))


def run_nuscenes(n):
    import pickle
    root = '/home/koyama/data/nuscenes_full_v_1_0/v1.0-trainval/'
    infos = pickle.load(open(root + 'nuscenes_infos_10sweeps_train.pkl', 'rb'))
    rows = []
    for info in infos[::max(1, len(infos) // n)][:n]:
        sw = info['sweeps']
        if not sw or sw[0]['transform_matrix'] is None or sw[0]['time_lag'] <= 0:
            continue
        v = np.linalg.norm(sw[0]['transform_matrix'][:2, 3]) / sw[0]['time_lag']
        p = np.fromfile(root + info['lidar_path'], dtype=np.float32).reshape(-1, 5)
        s, low = frame_swing(p[:, :3].astype(np.float64), p[:, 4].astype(np.int64))
        rows.append(dict(frame=os.path.basename(info['lidar_path']), speed=float(v), swing=s, low_el=low))
    return dict(rows=rows, by_speed=summarize(rows))


def run_pandaset(n):
    import pandas as pd
    from scipy.spatial.transform import Rotation, Slerp
    sys.path.insert(0, '/home/koyama/code/ST3D')
    from pcdet.datasets.pandaset.pandaset_rings import ORIGIN, load_cached_labels
    root, cache = '/home/koyama/data/pandaset/dataset/', '/home/koyama/data/pandaset_rings/v1'
    seqs = sorted(s for s in os.listdir(cache) if os.path.isdir(os.path.join(cache, s)))
    per = max(1, n // len(seqs))
    rows = []
    for sq in seqs:
        poses = json.load(open(root + sq + '/lidar/poses.json'))
        ts = np.array(json.load(open(root + sq + '/lidar/timestamps.json')))
        pos = np.array([[q['position'][a] for a in 'xyz'] for q in poses])
        rot = Rotation.from_quat([[q['heading'][a] for a in 'xyzw'] for q in poses])   # scipy order x, y, z, w
        slerp = Slerp(ts, rot)
        for i in np.linspace(1, len(ts) - 2, per).astype(int):
            if not os.path.exists(os.path.join(cache, sq, '%02d.npy' % i)):
                continue
            df = pd.read_pickle(root + sq + '/lidar/%02d.pkl.gz' % i)
            df = df[df.d == 0]
            w = df[['x', 'y', 'z']].to_numpy(dtype=np.float64)
            t = np.clip(df['t'].to_numpy(dtype=np.float64), ts[0], ts[-1])
            lab = load_cached_labels(cache, sq, i, len(w))
            v = np.linalg.norm(pos[i] - pos[i - 1]) / (ts[i] - ts[i - 1])
            # one pose for the frame (pandaset devkit lidar_points_to_ego)
            e_frame = rot[i].inv().apply(w - pos[i])
            # the pose at each point's own time
            pos_t = np.stack([np.interp(t, ts, pos[:, a]) for a in range(3)], axis=1)
            e_point = slerp(t).inv().apply(w - pos_t)
            s_f, low = frame_swing(e_frame - ORIGIN, lab)
            s_p, _ = frame_swing(e_point - ORIGIN, lab)
            rows.append(dict(frame='%s/%02d' % (sq, i), speed=float(v), swing=s_f, swing_point_pose=s_p,
                             t_span=float(t.max() - t.min()), frame_ts_minus_t_max=float(ts[i] - t.max()),
                             low_el=low))
    return dict(rows=rows, by_speed_frame_pose=summarize(rows, 'swing'),
                by_speed_point_pose=summarize(rows, 'swing_point_pose'))


def seam_steps(p, lab, c=0.0, win=1.5):
    """Across azimuth c (0 = straight ahead, 180 = straight behind), per laser: the median horizontal range of the points
    just past c minus that of the points just before c, when both sides hit one surface (ranges within 2.5 m, 4-40 m
    away). Medians over the lasers hitting vertical surfaces (median z > -1.2 m; the sensor is 1.73 m up) and over those
    hitting the ground (median z < -1.4 m). Where the rotation's 0.1 s time boundary lies, a vehicle driving at v gives:
    uncompensated, |step| about v * 0.1 s on static vertical surfaces and about 0 on the ground; compensated, the
    reverse. Away from the time boundary both read about 0. 'high' (median z > 0.3 m, over 2 m above the ground:
    buildings, trees, poles, signs) leaves out most vehicles, which move with the traffic."""
    a = np.mod(np.degrees(np.arctan2(p[:, 1], p[:, 0])) - c + 180.0, 360.0) - 180.0   # azimuth relative to c
    r = np.hypot(p[:, 0], p[:, 1])
    vert, grd, high = [], [], []
    for k in np.unique(lab):
        idx = np.where(lab == k)[0]
        s_, e_ = idx[(a[idx] > -win) & (a[idx] < 0)], idx[(a[idx] > 0) & (a[idx] < win)]
        if len(s_) < 3 or len(e_) < 3:
            continue
        rs, re = np.median(r[s_]), np.median(r[e_])
        if not (4.0 <= rs <= 40.0 and abs(re - rs) < 2.5):
            continue
        z = np.median(p[np.concatenate([s_, e_]), 2])
        if z > -1.2:
            vert.append(re - rs)
        elif z < -1.4:
            grd.append(re - rs)
        if z > 0.3:
            high.append(re - rs)

    def med(x):
        return float(np.median(x)) if len(x) >= 3 else np.nan
    return med(vert), med(grd), med(high)


def run_seam(n):
    """|seam_steps| ahead and behind on KITTI object frames (no speed) and on KITTI odometry frames (speed from poses)."""
    out = dict(kitti=[], semkitti=[])
    files = sorted(glob.glob('/home/koyama/data/kitti/training/velodyne/*.bin'))
    for f in files[::max(1, len(files) // n)][:n]:
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        lab, nl = kitti_lasers(p)
        if nl == 64:
            row = dict(frame=os.path.basename(f))
            for c in (0.0, 180.0):
                row['vert%d' % c], row['ground%d' % c], row['high%d' % c] = seam_steps(p, lab, c)
            out['kitti'].append(row)
    root = '/home/koyama/data/semantic_kitti/dataset/sequences/'
    for sq in ['%02d' % i for i in range(11)]:
        d = root + sq + '/'
        poses = np.loadtxt(d + 'poses.txt').reshape(-1, 3, 4)
        times = np.loadtxt(d + 'times.txt')
        fl = sorted(glob.glob(d + 'velodyne/*.bin'))
        for i in np.linspace(1, len(fl) - 1, max(1, n // 11)).astype(int):
            p = np.fromfile(fl[i], dtype=np.float32).reshape(-1, 4)
            lab, nl = kitti_lasers(p)
            if nl == 64:
                v = np.linalg.norm(poses[i][:, 3] - poses[i - 1][:, 3]) / max(times[i] - times[i - 1], 1e-6)
                row = dict(frame='%s/%06d' % (sq, i), speed=float(v))
                for c in (0.0, 180.0):
                    row['vert%d' % c], row['ground%d' % c], row['high%d' % c] = seam_steps(p, lab, c)
                out['semkitti'].append(row)

    def q(xs):
        xs = [abs(x) for x in xs if np.isfinite(x)]
        return dict(frames=len(xs), p10=round(float(np.percentile(xs, 10)), 3), median=round(float(np.median(xs)), 3),
                    p90=round(float(np.percentile(xs, 90)), 3)) if xs else {}
    keys = ('vert0', 'ground0', 'high0', 'vert180', 'ground180', 'high180')
    summ = dict(kitti={k: q([x[k] for x in out['kitti']]) for k in keys})
    for lo, hi in SPEED_BANDS:
        rows = [x for x in out['semkitti'] if lo <= x['speed'] < hi]
        summ['semkitti %g-%g m/s (v*0.1 s median %.2f m)' % (lo, hi, np.median([x['speed'] for x in rows]) * 0.1 if rows else 0)] = \
            {k: q([x[k] for x in rows]) for k in keys}
    return dict(rows=out, summary=summ)


def run_match(n):
    """KITTI object TRAINING scans that are also KITTI odometry scans (sequences 00-21): same file size and the same
    reflectance column point for point (compensation moves points, it does not reorder or drop them). For each match:
    the odometry frame's speed (poses), and the displacement odometry xyz - object xyz per point (0 if both releases
    store the scan the same way). The elevation swing of both copies beside. n = the most matches to keep."""
    root = '/home/koyama/data/semantic_kitti/dataset/sequences/'
    by_size = {}
    for sq in sorted(os.listdir(root)):
        for f in sorted(glob.glob(root + sq + '/velodyne/*.bin')):
            by_size.setdefault(os.path.getsize(f), []).append(f)
    files = sorted(glob.glob('/home/koyama/data/kitti/training/velodyne/*.bin'))
    pose_cache, rows = {}, []
    for f in files:
        cands = by_size.get(os.path.getsize(f), [])
        if not cands:
            continue
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        for g in cands:
            q = np.fromfile(g, dtype=np.float32).reshape(-1, 4)
            if not np.array_equal(p[:, 3], q[:, 3]):
                continue
            sq, i = g.split('/')[-3], int(os.path.basename(g)[:-4])
            if sq not in pose_cache:
                pose_cache[sq] = (np.loadtxt(root + sq + '/poses.txt').reshape(-1, 3, 4), np.loadtxt(root + sq + '/times.txt'))
            poses, times = pose_cache[sq]
            j = i - 1 if i > 0 else i + 1
            v = np.linalg.norm(poses[i][:, 3] - poses[j][:, 3]) / max(abs(times[i] - times[j]), 1e-6)
            d = np.linalg.norm(q[:, :3].astype(np.float64) - p[:, :3], axis=1)
            lab, nl = kitti_lasers(p)
            sw_obj = frame_swing(p[:, :3].astype(np.float64), lab)[0] if nl == 64 else np.nan
            lab2, nl2 = kitti_lasers(q)
            sw_odo = frame_swing(q[:, :3].astype(np.float64), lab2)[0] if nl2 == 64 else np.nan
            rows.append(dict(object=os.path.basename(f), odometry='%s/%06d' % (sq, i), speed=float(v),
                             v_times_0p1=float(v * 0.1), disp_median=float(np.median(d)),
                             disp_p99=float(np.percentile(d, 99)), disp_max=float(d.max()),
                             swing_object=sw_obj, swing_odometry=sw_odo))
            break
        if len(rows) >= n:
            break
    return dict(rows=rows, matched=len(rows), object_frames_scanned=files.index(f) + 1)


def selftest():
    """Synthetic flat-ground scan from a sensor 1.8 m up moving along x: uncompensated rings are flat, rings moved
    to the end of the rotation swing with speed."""
    T, h = 0.1, 1.8
    out = {}
    for v in (0.0, 5.0, 10.0):
        q_unc, q_cmp, lab = [], [], []
        for k, inc in enumerate((-24.0, -22.0, -20.0, -18.0)):
            th = np.radians(np.arange(0, 360, 0.2))
            tf = th / (2 * np.pi) * T
            rr = h / np.tan(np.radians(-inc))
            rel = np.stack([rr * np.cos(th), rr * np.sin(th), -h * np.ones_like(th)], axis=1)   # about the sensor at firing
            q_unc.append(rel)
            q_cmp.append(rel + np.stack([v * (tf - T), 0 * tf, 0 * tf], axis=1))   # about the sensor at time T
            lab.append(np.full(len(th), k))
        lab = np.concatenate(lab)
        out[v] = (frame_swing(np.concatenate(q_unc), lab)[0], frame_swing(np.concatenate(q_cmp), lab)[0])
    for v, (u, c) in out.items():
        print('v %4.1f m/s: swing uncompensated %.3f deg, compensated %.3f deg' % (v, u, c))
    assert out[0.0][0] < 0.01 and out[0.0][1] < 0.01, out
    assert out[10.0][0] < 0.01 and out[10.0][1] > 2.0, out
    assert out[10.0][1] > out[5.0][1] > 0.5, out
    lab_test = kitti_lasers(np.array([[np.cos(a), np.sin(a), 0, 0] for _ in range(3)
                                      for a in np.radians(np.arange(0.1, 360, 1.0))], dtype=np.float32))[1]
    assert lab_test == 3, lab_test
    print('selftest passed')


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest()
        sys.exit(0)
    ds, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    res = dict(kitti=run_kitti, semkitti=run_semkitti, nuscenes=run_nuscenes, pandaset=run_pandaset,
               seam=run_seam, match=run_match)[ds](n)
    res['dataset'], res['n_requested'] = ds, n
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float))
