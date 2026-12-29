"""Rule M3 (experiments_md T05 §5 item 138 (h)) for the nuScenes source toward Lyft-40, Lyft-64, PandaSet-64 and
PandaSet-GT, per nuScenes platform (Boston n008, Singapore n015). Requested by the paper session 2026-12-20 ~11:05 JST
(its user approved N->L_40; the other three are its addition). ANALYSIS, CPU only; reads no label of any dataset.

M2 as item137_direction_parity.py and depth_sensitivity_parity_curve.py compute it: mean points per frame per 5-m bin,
5-70 m, on the voxel input (each side's own SHIFT_COOR, then x, y, z inside POINT_CLOUD_RANGE), inside the target's scored
horizontal FOV on both sides (PandaSet-GT: its +-30 deg cone; the other three: 360 deg). The voxel input of each side is
read from the eval config that scores the nuScenes source-only detector on that target (tab:ctrladabn). Source: the same
100 anchors per platform as the 2026-10-17 V1 run (dsp.part_nuscenes), accumulated over its grid so that N* and N_cap
(150,000) come with the class. Targets: 200 TRAIN frames, Lyft strided as item 137, PandaSet by dsp.part_pandaset's seeded
draw.

Procedure checks (nothing is read unless both pass): the 360-deg nuScenes snapshots reproduce the stored 2026-10-17
nuscenes.pkl exactly, and the PandaSet-GT target histograms reproduce the stored pandaset.pkl exactly.

    python3 analysis/item138_nuscenes_direction.py --out DIR [--procs 8] [--smoke]
"""
import argparse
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
import item137_direction_parity as i137  # noqa: E402

STORED = Path('/home/koyama/data/depth_sensitivity_20261017')
EVAL = {   # target: eval config of the nuScenes source-only detector on that target
    'N->L_40': 'cfgs/da-ieee-access-analysis/factorswap-lyft40/centerpoint-factorswap-lyft40-evalonly-nuscenes-oracle-on-lyft40.yaml',
    'N->L_64': 'cfgs/da-ieee-access-analysis/factorswap-lyft64/centerpoint-factorswap-lyft64-evalonly-nuscenes-oracle-on-lyft64.yaml',
    'N->P_s': 'cfgs/da-ieee-access-analysis/factorswap-pandaset/centerpoint-factorswap-pandaset-evalonly-nuscenes-oracle-on-pandaset.yaml',
    'N->P_f': 'cfgs/da-ieee-access-analysis/item89/centerpoint-item89-evalonly-nuscenes-oracle-on-pandargt.yaml',
}
CONE = (-30.0, 30.0)


def load_blocks(path):
    import yaml
    c = yaml.safe_load(open(dsp.TOOLS / path))
    return c['DATA_CONFIG'], c['DATA_CONFIG_TAR']


def pd_cone(t):
    deg = float(t.get('EVAL_FOV_DEGREE', 60.0)); head = float(t.get('EVAL_FOV_HEADING', 0.0))
    return (-head - deg / 2.0, -head + deg / 2.0)


def pandaset_target_jobs(t, n, cone):
    """dsp.part_pandaset's draw: one rng, the 100-anchor draw first, then the target draw."""
    frames = []
    for s in list(t['SEQUENCES']['train']):
        frames += [(s, f) for f in sorted(int(p.name[:2]) for p in (dsp.PD_ROOT / s / 'lidar').glob('*.pkl.gz'))]
    rng = np.random.default_rng(20261017)
    rng.choice(len(frames), min(100, len(frames)), replace=False)
    pick = [frames[i] for i in sorted(rng.choice(len(frames), min(200, len(frames)), replace=False))][:n]
    return pick, frames


def pd_target_dev(job):
    seq, frame, geo, fov, device = job
    p = dsp.pd_points(seq, frame, dsp.pd_pose(seq, frame), device)
    return dsp.target_hist(p, geo, np.array([1.0, 0]), np.array([0, 1.0]), fov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    blocks = {k: load_blocks(v) for k, v in EVAL.items()}
    sgeo = dsp.geometry(blocks['N->L_40'][0])
    for k, (s, _) in blocks.items():
        g = dsp.geometry(s)
        assert all(np.allclose(g[x], sgeo[x]) for x in ('pcr', 'shift', 'voxel_size')) and g['cap'] == sgeo['cap'], k
    stored = pickle.load(open(STORED / 'nuscenes.pkl', 'rb'))
    for plat in ('n008', 'n015'):
        g = stored[plat + '_geo']
        assert all(np.allclose(g[x], sgeo[x]) for x in ('pcr', 'shift', 'voxel_size')) and g['cap'] == sgeo['cap'], plat
    grid = [n for n in stored['grid'] if n <= (3 if a.smoke else 80)]
    nanch = 3 if a.smoke else 100
    nfr = 3 if a.smoke else 200

    # --- source: rebuild the stored anchors (dsp.part_nuscenes's selection) with the cone in place of the KITTI wedge
    cfg_k = dsp.run_cfg('nuscenes2kitti')
    root = dsp.DATA / 'nuscenes' / 'v1.0-trainval'
    meta = root / 'v1.0-trainval'
    logs = {l['token']: l for l in json.load(open(meta / 'log.json'))}
    scene_log = {s['token']: logs[s['log_token']] for s in json.load(open(meta / 'scene.json'))}
    log_of = {s['token']: scene_log[s['scene_token']] for s in json.load(open(meta / 'sample.json'))}
    infos = pickle.load(open(root / cfg_k['DATA_CONFIGS']['NUSCENES_N008']['INFO_PATH']['train'][0], 'rb'))
    jobs = {}
    for plat in ('n008', 'n015'):
        sub = [i for i in infos if log_of[i['token']]['vehicle'] == plat]
        step = max(1, len(sub) // 100)
        anchors = sub[::step][:100][:nanch]
        jobs[plat] = [(root, dict(lidar_path=x['lidar_path'], ref_from_car=np.asarray(x['ref_from_car']),
                                  sweeps=[dict(lidar_path=s['lidar_path'], transform_matrix=s['transform_matrix'])
                                          for s in x['sweeps'][:max(grid) - 1]]),
                       grid, sgeo, CONE) for x in anchors]
    del infos, log_of
    res = dict(grid=grid, source_geo={k: np.asarray(v).tolist() for k, v in sgeo.items()}, checks={}, pairs={})
    src = {}
    with Pool(a.procs) as pool:
        for plat, js in jobs.items():
            t1 = time.time()
            rows = pool.map(dsp.ns_anchor, js, chunksize=1)
            src[plat] = rows
            # check 1: the 360-deg snapshots ('waymo' key) equal the stored run's, anchor by anchor, at every grid N
            mx = 0.0
            for mine, ref in zip(rows, stored[plat]):
                for n in mine[0]['waymo']:
                    for v in ('V1', 'nvox'):
                        x = np.asarray(mine[0]['waymo'][n][v], float); r = np.asarray(ref[0]['waymo'][n][v], float)
                        mx = max(mx, float(np.max(np.abs(x - r) / np.maximum(np.abs(r), 1.0))))
            res['checks']['nuscenes_360_' + plat] = dict(anchors=len(rows), max_rel=mx, passed=mx <= 1e-9)
            print('%s: %d anchors in %.0f s; check vs stored 360 deg: max_rel %.3g' % (plat, len(rows), time.time() - t1, mx),
                  flush=True)

        # --- targets
        tars = {}
        for name, (s, t) in blocks.items():
            tgeo = dsp.geometry(t)
            kind = i137.kind_of(t)
            if kind == 'lyft':
                tj, fov = i137.target_jobs(t, nfr)
                tars[name] = (pool.map(i137.target_frame, tj, chunksize=1), fov, dict(frames=len(tj)))
            else:
                dev = int(t['LIDAR_DEVICE'])
                fov = pd_cone(t) if t.get('EVAL_FOV_FILTER') else (None, None)
                pick, frames = pandaset_target_jobs(t, nfr, fov)
                tars[name] = (pool.map(pd_target_dev, [(sq, f, tgeo, fov, dev) for sq, f in pick], chunksize=1), fov,
                              dict(frames=len(pick), device=dev))
            print('%s: target %s %d frames, shift %s, FOV %s' % (name, t['DATASET'], len(tars[name][0]),
                                                                 tgeo['shift'], tars[name][1]), flush=True)
    # check 2: PandaSet-GT target histograms equal the stored run's
    pdst = pickle.load(open(STORED / 'pandaset.pkl', 'rb'))
    mine = tars['N->P_f'][0]; ref = pdst['flash'][:len(mine)]
    assert tuple(tars['N->P_f'][1]) == tuple(pdst['cone'])
    mx = float(max(np.max(np.abs(np.asarray(x['V1']) - np.asarray(r['V1'])) / np.maximum(np.abs(np.asarray(r['V1'])), 1.0))
                   for x, r in zip(mine, ref)))
    res['checks']['pandargt_target'] = dict(frames=len(mine), max_rel=mx, passed=mx <= 1e-9)
    print('check vs stored PandaSet-GT targets: max_rel %.3g' % mx, flush=True)
    passed = all(c['passed'] for c in res['checks'].values())
    res['checks_passed'] = passed

    # --- curves per pair and platform
    for name, (rows_t, fov, meta_t) in tars.items():
        key = 'kitti' if name == 'N->P_f' else 'waymo'     # ns_anchor's 'kitti' slot holds the cone here
        for plat in ('n008', 'n015'):
            srows = [r[0][key] for r in src[plat]]
            c = dsp.curve(srows, rows_t, 'V1', grid, sgeo['cap'])
            c['cls'] = i137.classify(c) if passed else 'NOT READ (procedure check failed): ' + i137.classify(c)
            c.update(target=dict(meta_t, fov=list(fov) if fov[0] is not None else None,
                                 dataset=blocks[name][1]['DATASET'], config=EVAL[name]))
            res['pairs']['%s, %s' % (name, plat)] = c
            r1 = c['rows'][0]
            print('%-16s %-8s N=1 ok %2d/13 min %.2f  N* %s  N*_20 %s  N_cap %s  %s' % (
                '%s %s' % (name, plat), c['cls'][:8], r1['bins_ok'], r1['min_ratio'], c['N_star'], c['N_star20'],
                c['N_cap'], ' '.join('%.2f' % x for x in r1['ratio'])), flush=True)
    fn = out / ('item138_nuscenes_direction%s.json' % ('_smoke' if a.smoke else ''))
    with open(fn, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    print('checks passed: %s; wrote %s in %.0f s' % (passed, fn, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
