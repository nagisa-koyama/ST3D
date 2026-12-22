"""Item 137 C (experiments_md 20261003_05 §5 item 137): is a source denser or sparser than its target?

ANALYSIS, CPU only. Reads unlabelled TRAIN point clouds of both sides and the published KITTI camera wedge; reads no
label of any dataset and selects nothing after a target-label result.

Criterion (fixed in item 137 before this ran): the source counts as denser when ONE source frame (N = 1) reaches the
target's mean points per frame in every 5-m bin from 5 to 70 m (13 bins, ratio >= 1.00) on the voxel input (each side's
own SHIFT_COOR, then x, y, z inside POINT_CLOUD_RANGE) inside the target's scoring region (KITTI: the camera's wedge
from each frame's calibration; nuScenes, Lyft-64, Waymo: 360 deg). That is V1 of depth_sensitivity_parity_curve.py at
N = 1, computed with its own helpers (Accumulator, target_hist, kitti_camera_wedge, curve). A sparser source gets N*
(smallest N with all 13 bins >= 1.00) and N_cap (largest N <= N* with at most 10 % of anchors above the source config's
MAX_NUMBER_OF_VOXELS train), as `curve` computes them.

Validation: the six existing pairs must come out as the paper classes them. W->N, P_s->N and L->N (both Lyft platforms)
are computed here on their method rows' blocks; N->K, N->W and P_s->P_f are read from the stored 2026-10-17 V1 rows at
N = 1. Procedure check: the KITTI and Waymo target loaders here reproduce the stored 2026-10-17 V1 target histograms on
the stored frames and geometry. The five pairs Fig. 3 added (L_40->N, L_64->N, L_40->L_64, W->K, W->L_64) are computed in the
same run but marked NOT READ unless all six validate (the user, 2026-12-20 02:14 JST, relayed by the paper session).

Accumulation for a sparser new source, ego motion only (compensation moves only labelled objects): Lyft by its stored
sweeps (LyftDataset.get_lidar_with_sweeps: keyframe as stored, sweeps with remove_ego_points(1.0) and their
transform_matrix), Waymo by the preceding frames of the same sequence (WaymoDataset.get_lidar_with_sweeps:
inv(pose_anchor) @ pose_j, stopping at the first gap).

    python3 analysis/item137_direction_parity.py --out DIR [--anchors 100] [--frames 200] [--procs 8] [--smoke]
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_sensitivity_parity_curve as dsp  # noqa: E402

TOOLS = dsp.TOOLS
DATA = dsp.DATA
STORED = Path('/home/koyama/data/depth_sensitivity_20261017')
GRID = list(range(1, 11))            # Lyft: MAX_SWEEPS 10 at most (9 stored sweeps); Waymo: the same grid
I135 = 'cfgs/da-ieee-access-analysis/item135/centerpoint-item135-%s.yaml'
I136 = 'cfgs/da-ieee-access-analysis/item136/centerpoint-item136-%s.yaml'
FOV360 = (None, None)

# name: (role, source spec, target spec, accumulate?)
#   source spec: ('wandb', run id, block) or ('cfg', path, block); block None = DATA_CONFIG, else DATA_CONFIGS[block]
#   target spec: the same, block 'TAR' = DATA_CONFIG_TAR
PAIRS = {
    'W->N (27807)': ('validate denser', ('wandb', '87h61vfd', None), ('wandb', '87h61vfd', 'TAR'), False),
    'P_s->N (28034)': ('validate denser', ('wandb', 'lf9c36yn', None), ('wandb', 'lf9c36yn', 'TAR'), False),
    'L->N, Lyft-40 platform (39988)': ('validate denser', ('wandb', 'itfkc9od', 'LYFT_40BEAM'),
                                       ('wandb', 'itfkc9od', 'TAR'), False),
    'L->N, Lyft-64 platform (39988)': ('validate denser', ('wandb', 'itfkc9od', 'LYFT_64BEAM'),
                                       ('wandb', 'itfkc9od', 'TAR'), False),
    # the five pairs Fig. 3 added: read only if the six existing pairs validate (the user, 2026-12-20 02:14 JST, relayed)
    'L_40->N at 1.75': ('apply', ('cfg', I135 % 'ol40-on-nuscenes-p', 'LYFT_40BEAM'),
                        ('cfg', I135 % 'ol40-on-nuscenes-p', 'TAR'), True),
    'L_64->N at 2.10': ('apply', ('cfg', I135 % 'ol64-on-nuscenes-ruleg', None),
                        ('cfg', I135 % 'ol64-on-nuscenes-ruleg', 'TAR'), True),
    'L_40->L_64': ('apply', ('cfg', I135 % 'ol40-on-lyft64-ruleg', 'LYFT_40BEAM'),
                   ('cfg', I135 % 'ol40-on-lyft64-ruleg', 'TAR'), True),
    'W->K': ('apply', ('cfg', I136 % 'w-on-kitti-ruleg', None), ('cfg', I136 % 'w-on-kitti-ruleg', 'TAR'), True),
    'W->L_64': ('apply', ('cfg', I136 % 'w-on-lyft64-ruleg', None), ('cfg', I136 % 'w-on-lyft64-ruleg', 'TAR'), True),
}
STORED_SPARSER = {          # existing sparser pairs: stored 2026-10-17 V1 rows (summary.json keys)
    'N->K, n008': 'nuscenes2kitti/n008/V1', 'N->K, n015': 'nuscenes2kitti/n015/V1',
    'N->W, n008': 'nuscenes2waymo/n008/V1', 'N->W, n015': 'nuscenes2waymo/n015/V1',
    'P_s->P_f': 'spin2flash/pandar64/V1',
}


# ----------------------------------------------------------------------------------------------------------------
# configs
# ----------------------------------------------------------------------------------------------------------------
def _wandb_cfg(run_id):
    hits = sorted(dsp.WANDB.glob('run-*-%s/files/config.yaml' % run_id)) + \
        sorted((TOOLS / 'wandb').glob('run-*-%s/files/config.yaml' % run_id))
    assert hits, 'no W&B config for run %s' % run_id
    import yaml
    c = yaml.safe_load(open(hits[0]))
    return {k: (v['value'] if isinstance(v, dict) and 'value' in v else v) for k, v in c.items()}


def block(spec):
    import yaml
    kind, ref, name = spec
    cfg = _wandb_cfg(ref) if kind == 'wandb' else yaml.safe_load(open(TOOLS / ref))
    if name == 'TAR':
        return cfg['DATA_CONFIG_TAR']
    if name is None:
        b = cfg.get('DATA_CONFIG')
        if b is None:                                   # a DATA_CONFIGS run with one source block
            assert len(cfg['DATA_CONFIGS']) == 1, list(cfg['DATA_CONFIGS'])
            b = next(iter(cfg['DATA_CONFIGS'].values()))
        return b
    return cfg['DATA_CONFIGS'][name]


def kind_of(b):
    return {'WaymoDataset': 'waymo', 'LyftDataset': 'lyft', 'NuScenesDataset': 'nuscenes', 'KittiDataset': 'kitti',
            'PandasetDataset': 'pandaset'}[b['DATASET']]


def strided(items, n):
    step = max(1, len(items) // n)
    return items[::step][:n]


# ----------------------------------------------------------------------------------------------------------------
# loaders (x, y, z, intensity in the frame the training loader returns, before SHIFT_COOR)
# ----------------------------------------------------------------------------------------------------------------
LYFT_64_HOSTS = ('host-a101', 'host-a102')       # LyftDataset.LIDAR_64_HOSTS


def lyft_root(b):
    return DATA / Path(b['DATA_PATH']).name / b['VERSION']


def lyft_frames(b):
    """Train infos after LIDAR_CONFIG and KEEP_FRAMES, in info order (LyftDataset.include_lyft_data)."""
    root = lyft_root(b)
    infos = []
    for p in b['INFO_PATH']['train']:
        infos += pickle.load(open(root / p, 'rb'))
    cfg = b.get('LIDAR_CONFIG')
    if cfg is not None and str(cfg).lower() != 'all':
        want64 = str(cfg) == '64'
        infos = [i for i in infos if (Path(i['lidar_path']).name.split('_')[0] in LYFT_64_HOSTS) == want64]
    keep = b.get('KEEP_FRAMES')
    if keep:
        raw = open(keep['LIST'], 'rb').read()
        assert hashlib.sha256(raw).hexdigest() == keep['SHA256'], 'KEEP_FRAMES list changed'
        want = set(raw.decode().split())
        infos = [i for i in infos if Path(i['lidar_path']).stem in want]
        assert len(infos) == len(want), (len(infos), len(want))
    return root, infos


def _lyft_bin(path):
    p = np.fromfile(str(path), dtype=np.float32)
    p = p[: len(p) - len(p) % 5]
    return p.reshape([-1, 5])[:, :4]


def lyft_clouds(root, info, nmax):
    """Yields the keyframe, then each stored sweep in the anchor frame (get_lidar_with_sweeps / get_sweep)."""
    yield _lyft_bin(root / info['lidar_path'])
    for s in info['sweeps'][:nmax - 1]:
        q = _lyft_bin(root / s['lidar_path'])
        q = q[~((np.abs(q[:, 0]) < 1.5) & (np.abs(q[:, 1]) < 1.0))]      # remove_ego_points(center_radius=1.0)
        if s['transform_matrix'] is not None:
            tm = np.asarray(s['transform_matrix'])
            q = np.column_stack([q[:, :3] @ tm[:3, :3].T + tm[:3, 3], q[:, 3]])
        yield q


def waymo_dir(b):
    return DATA / Path(b['DATA_PATH']).name / b['PROCESSED_DATA_TAG']


def waymo_points(d, seq, idx):
    a = np.load(d / seq / ('%04d.npy' % idx))
    return a[a[:, 5] == -1][:, :4]                    # NLZ filter, as get_lidar and dsp.part_targets


def waymo_poses(d, seq):
    infos = pickle.load(open(d / seq / ('%s.pkl' % seq), 'rb'))
    return {int(i['point_cloud']['sample_idx']): np.asarray(i['pose']) for i in infos}


def waymo_clouds(d, seq, idx, nmax, poses=None):
    """The anchor, then the preceding frames of the sequence in the anchor's vehicle frame (stops at the first gap)."""
    yield waymo_points(d, seq, idx)
    if nmax <= 1:
        return
    poses = poses if poses is not None else waymo_poses(d, seq)
    S = np.linalg.inv(poses[idx])
    for j in range(idx - 1, idx - nmax, -1):
        if j not in poses:
            return
        T = S @ poses[j]
        q = waymo_points(d, seq, j)
        yield np.column_stack([q[:, :3] @ T[:3, :3].T + T[:3, 3], q[:, 3]])


def waymo_anchor_files(b, n):
    """One frame from each of n strided train sequences, chosen as dsp.part_targets chooses them."""
    seqs = [l.strip().replace('.tfrecord', '') for l in open(DATA / 'waymo/ImageSets/train.txt') if l.strip()]
    si = int(b['SAMPLED_INTERVAL']['train'])
    d = waymo_dir(b)
    out = []
    for j, s in enumerate(np.linspace(0, len(seqs) - 1, n).round().astype(int)):
        files = [f for f in sorted((d / seqs[s]).glob('*.npy')) if int(f.stem) % si == 0]
        out.append((seqs[s], int(files[(j * 37) % len(files)].stem)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# per-anchor / per-frame statistics
# ----------------------------------------------------------------------------------------------------------------
def source_anchor(job):
    """{N: snapshot} for one source anchor; an anchor short of N keeps its deepest cloud (dsp.curve's convention)."""
    kind, ref, grid, geo, fov = job
    acc = dsp.Accumulator(geo, np.array([1.0, 0]), np.array([0, 1.0]), {'t': fov})
    if kind == 'lyft':
        root, info = ref
        clouds = lyft_clouds(root, info, max(grid))
    elif kind == 'waymo':
        d, seq, idx = ref
        clouds = waymo_clouds(d, seq, idx, max(grid))
    elif kind == 'pandaset':
        seq, frame = ref
        clouds = iter([dsp.pd_points(seq, frame, dsp.pd_pose(seq, frame), 0)])
    else:
        raise ValueError(kind)
    snaps, n = {}, 0
    for q in clouds:
        acc.add(q, True)
        n += 1
        if n in grid:
            snaps[n] = acc.snapshot()['t']
    if n not in snaps:
        snaps[n] = acc.snapshot()['t']
    return snaps


def target_frame(job):
    kind, ref, geo = job
    if kind == 'kitti':
        info = ref
        lo, hi, _ = dsp.kitti_camera_wedge([info])
        idx = info['point_cloud']['lidar_idx']
        p = np.fromfile(str(DATA / ('kitti/training/velodyne/%s.bin' % idx)), dtype=np.float32).reshape([-1, 4])
        return dsp.target_hist(p, geo, np.array([1.0, 0]), np.array([0, 1.0]), (lo, hi))
    if kind == 'waymo':
        d, seq, idx = ref
        return dsp.target_hist(waymo_points(d, seq, idx), geo, np.array([1.0, 0]), np.array([0, 1.0]), FOV360)
    if kind == 'lyft':
        root, info = ref
        return dsp.target_hist(_lyft_bin(root / info['lidar_path']), geo, np.array([1.0, 0]), np.array([0, 1.0]),
                               FOV360)
    if kind == 'nuscenes':
        root, path = ref
        return dsp.target_hist(dsp._ns_load(root, path, 1.5), geo, np.array([1.0, 0]), np.array([0, 1.0]), FOV360)
    if kind == 'pandaset':                              # item 147: Pandar64 as the target, 360 deg (rule A)
        seq, frame, device = ref
        return dsp.target_hist(dsp.pd_points(seq, frame, dsp.pd_pose(seq, frame), device), geo, np.array([1.0, 0]),
                               np.array([0, 1.0]), FOV360)
    raise ValueError(kind)


def source_jobs(b, n, grid, fov):
    kind, geo = kind_of(b), dsp.geometry(b)
    if kind == 'lyft':
        root, infos = lyft_frames(b)
        return [(kind, (root, i), grid, geo, fov) for i in strided(infos, n)], dict(frames=len(infos))
    if kind == 'waymo':
        d = waymo_dir(b)
        return [(kind, (d, s, i), grid, geo, fov) for s, i in waymo_anchor_files(b, n)], {}
    if kind == 'pandaset':                              # dsp.part_pandaset's seeded draw over the train frames
        assert int(b['LIDAR_DEVICE']) == 0
        frames = []
        for s in list(b['SEQUENCES']['train']):
            frames += [(s, f) for f in sorted(int(p.name[:2]) for p in (dsp.PD_ROOT / s / 'lidar').glob('*.pkl.gz'))]
        rng = np.random.default_rng(20261017)
        pick = [frames[i] for i in sorted(rng.choice(len(frames), min(n, len(frames)), replace=False))]
        return [(kind, r, grid, geo, fov) for r in pick], dict(frames=len(frames))
    raise ValueError(kind)


def target_jobs(b, n):
    kind, geo = kind_of(b), dsp.geometry(b)
    if kind == 'kitti':
        infos = pickle.load(open(DATA / 'kitti' / b['INFO_PATH']['train'][0], 'rb'))
        sel = strided(infos, n)
        lo = float(np.median([dsp.kitti_camera_wedge([i])[0] for i in sel]))
        hi = float(np.median([dsp.kitti_camera_wedge([i])[1] for i in sel]))
        return [(kind, i, geo) for i in sel], (lo, hi)
    if kind == 'lyft':
        root, infos = lyft_frames(b)
        return [(kind, (root, i), geo) for i in strided(infos, n)], FOV360
    if kind == 'nuscenes':
        root = DATA / 'nuscenes' / b['VERSION']
        infos = pickle.load(open(root / b['INFO_PATH']['train'][0], 'rb'))
        return [(kind, (root, i['lidar_path']), geo) for i in strided(infos, n)], FOV360
    if kind == 'waymo':
        d = waymo_dir(b)
        return [(kind, (d, s, i), geo) for s, i in waymo_anchor_files(b, n)], FOV360
    if kind == 'pandaset':
        # item 147: Pandar64 (LIDAR_DEVICE 0) as the target, scored over 360 deg under rule A; the TRAIN frames drawn as
        # source_jobs draws them (seeded, not strided: a stride aliases onto a few positions of the 80-frame sequences).
        # PandarGT (device 1) is scored in its cone and is not a target here.
        device = int(b['LIDAR_DEVICE'])
        assert device == 0 and not b.get('EVAL_FOV_FILTER', False), 'only Pandar64 over 360 deg is a target here'
        frames = []
        for s in list(b['SEQUENCES']['train']):
            frames += [(s, f) for f in sorted(int(p.name[:2]) for p in (dsp.PD_ROOT / s / 'lidar').glob('*.pkl.gz'))]
        rng = np.random.default_rng(20261017)
        pick = [frames[i] for i in sorted(rng.choice(len(frames), min(n, len(frames)), replace=False))]
        return [(kind, (s, f, device), geo) for s, f in pick], FOV360
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------------------------
# classification (unit-tested)
# ----------------------------------------------------------------------------------------------------------------
def classify(c):
    """'denser' when the N = 1 row has all 13 bins >= 1.00, else 'sparser'."""
    r1 = next(r for r in c['rows'] if r['N'] == 1)
    return 'denser' if r1['bins_ok'] == 13 else 'sparser'


def validation(classes):
    """classes: {pair: 'denser' | 'sparser'} for the six existing pairs (nuScenes split per platform)."""
    want = {k: ('denser' if k.split(' ')[0] in ('W->N', 'P_s->N', 'L->N,') else 'sparser') for k in classes}
    bad = {k: classes[k] for k in classes if classes[k] != want[k]}
    return dict(passed=not bad, failed=bad, expected=want)


def lyft_sweep_counts(b, nmax):
    root, infos = lyft_frames(b)
    have = np.array([len(i['sweeps']) for i in infos])
    return {int(n): int(np.sum(have >= n - 1)) for n in range(1, nmax + 1)}, len(infos)


# ----------------------------------------------------------------------------------------------------------------
# procedure check
# ----------------------------------------------------------------------------------------------------------------
def procedure_check(procs, limit=None):
    """The stored 2026-10-17 KITTI and Waymo target frames, re-read here at their stored geometry (first `limit`)."""
    tg = pickle.load(open(STORED / 'targets.pkl', 'rb'))
    out = {}
    infos = pickle.load(open(DATA / 'kitti/kitti_infos_train.pkl', 'rb'))
    sel = strided(infos, len(tg['kitti']))[:limit]
    wj = [('waymo', (Path(f).parent.parent, Path(f).parent.name, int(Path(f).stem)), tg['waymo_geo'])
          for f in tg['waymo_files']][:limit]
    with Pool(procs) as pool:
        k = pool.map(target_frame, [('kitti', i, tg['kitti_geo']) for i in sel])
        w = pool.map(target_frame, wj)
    for name, mine, ref in (('kitti', k, tg['kitti'][:limit]), ('waymo', w, tg['waymo'][:limit])):
        a = np.array([m['V1'] for m in mine]); r = np.array([x['V1'] for x in ref])
        rel = float(np.max(np.abs(a - r) / np.maximum(np.abs(r), 1.0)))
        out[name] = dict(frames=len(mine), max_rel=rel, passed=bool(a.shape == r.shape and rel <= 1e-9))
    return out


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--anchors', type=int, default=100)
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.anchors, args.frames = 3, 3
    out = Path(args.out); os.makedirs(out, exist_ok=True)
    sfx = '_smoke' if args.smoke else ''
    t0 = time.time()
    res = dict(procedure_check=procedure_check(args.procs, 3 if args.smoke else None), pairs={})
    print('procedure check:', json.dumps(res['procedure_check']), flush=True)
    with Pool(args.procs) as pool:
        for name, (role, s_spec, t_spec, accumulate) in PAIRS.items():
            sb, tb = block(s_spec), block(t_spec)
            tj, fov = target_jobs(tb, args.frames)
            grid = (GRID[:3] if args.smoke else GRID) if accumulate else [1]
            sj, smeta = source_jobs(sb, args.anchors, grid, fov)
            t1 = time.time()
            src = pool.map(source_anchor, sj, chunksize=1)
            tar = pool.map(target_frame, tj, chunksize=1)
            sgeo = dsp.geometry(sb)
            c = dsp.curve(src, tar, 'V1', grid, sgeo['cap'])
            c.update(role=role, cls=classify(c), source=dict(spec=list(s_spec), dataset=sb['DATASET'],
                     shift=sgeo['shift'].tolist(), cap=sgeo['cap'], anchors=len(sj), **smeta),
                     target=dict(spec=list(t_spec), dataset=tb['DATASET'], shift=dsp.geometry(tb)['shift'].tolist(),
                                 frames=len(tj), fov=list(fov)),
                     target_mean_points_5_70=float(np.sum(np.mean([r['V1'] for r in tar], axis=0)[dsp.BAND])))
            if accumulate and kind_of(sb) == 'lyft':
                c['lyft_frames_with_sweeps'], c['lyft_frames'] = lyft_sweep_counts(sb, max(GRID))
            res['pairs'][name] = c
            r1 = c['rows'][0]
            print('%-40s %-8s N=1 ok %2d/13 min %.2f  N* %s  N*_20 %s  N_cap %s  (%.0f s)  %s' % (
                name, c['cls'], r1['bins_ok'], r1['min_ratio'], c['N_star'], c['N_star20'], c['N_cap'], time.time() - t1,
                ' '.join('%.2f' % x for x in r1['ratio'])), flush=True)
    stored = json.load(open(STORED / 'summary.json'))
    res['stored_sparser'] = {}
    for name, key in STORED_SPARSER.items():
        c = stored[key]; c = dict(c, cls=classify(c))
        res['stored_sparser'][name] = c
        r1 = c['rows'][0]
        print('%-40s %-8s N=1 ok %2d/13 min %.2f  (stored %s)  %s' % (
            name, c['cls'], r1['bins_ok'], r1['min_ratio'], key, ' '.join('%.2f' % x for x in r1['ratio'])), flush=True)
    classes = {k: v['cls'] for k, v in res['pairs'].items() if v['role'] == 'validate denser'}
    classes.update({k: v['cls'] for k, v in res['stored_sparser'].items()})
    res['validation'] = validation(classes)
    print('validation:', json.dumps(res['validation']), flush=True)
    if not res['validation']['passed']:
        for k, v in res['pairs'].items():
            if v['role'] == 'apply':
                v['cls'] = 'NOT READ (validation failed): ' + v['cls']
        print('VALIDATION FAILED: the five added pairs are not read; ratios go to the user', flush=True)
    with open(out / ('item137_direction%s.json' % sfx), 'w') as f:
        json.dump(res, f, indent=1, default=float)
    print('wrote %s in %.0f s' % (out / ('item137_direction%s.json' % sfx), time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
