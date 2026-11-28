"""Item 73's swap values and lattice gate, measured before any GPU row (experiments_md 20261003_05 §5 item 73, design fixed
2026-11-29 01:52 JST). TRAIN splits only; ANALYSIS (the Car range histogram reads TRAIN labels, as item 34's). CPU; run
as a Slurm CPU job from ST3D/tools inside the container.

Each frame goes through its TRAINING loader up to (not into) prepare_data, augmentation off, so the cloud and boxes are
what the arms and prepare_data's zero-point filter see. PandarGT is R1's training block
(centerpoint-pandaset-flash2flash.yaml, LIDAR_DEVICE 1); nuScenes is the family's source block
(centerpoint-sourceonly-nuscenes.yaml, MAX_SWEEPS 1, LIDAR_TOP at the loader origin).

THE CONE is the evaluation's: box centres or points with |atan2(y, x)| < 30 deg and x > 0, about the LOADER origin.
  - density (row 1): per frame, points inside POINT_CLOUD_RANGE and the cone per horizontal-radius bin (EDGES). The mean
    over frames on each dataset gives RATE[b] = min(1, rho_nuS / rho_GT).
  - label range (row 6): Car boxes (model class) with >= 1 point of the loaded cloud (prepare_data's count) and centre
    inside POINT_CLOUD_RANGE x / y and the cone, per BOX_EDGES bin. KEEP is item 24's rule (factorswap_pl_stats.py):
    min(1, (p_nus / p_GT) / max over bins with >= 50 PandarGT boxes).
  - lattice gate (rows 2-3), on LAT_FRAMES strided PandarGT frames: cells (line k, 0.332-deg azimuth bin) about the fitted
    sensor origin. A cell is COVERED if PandarGT has a return whose elevation rounds to its line (within half a line
    spacing) and whose azimuth about the sensor is within +-30 deg, on BOTH sides of the line (or within TOL of it): the
    line passes through the region the sensor sampled in that cell, so a line beyond the FOV's edge is not counted. It is
    FILLED if one of its returns lies within TOL of the line (what LATTICE_THIN keeps). The fill rate is taken over covered cells whose median 3D range about the origin is
    10-50 m. Gate: >= 0.90. Also P's in-cone points per bin against nuScenes' (beside).

    python analysis/item73_flash_stats.py measure [--workers 8]     # -> /home/koyama/data/item73/stats.json
    python analysis/item73_flash_stats.py configs                   # -> the item 73 swap configs from stats.json
"""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
os.chdir(TOOLS)
import _init_path  # noqa: E402,F401
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets import lattice_swap as ls  # noqa: E402
from pcdet.datasets.loader_factor_swap import oracle_counts  # noqa: E402
from pcdet.datasets.waymo.waymo_factor_swap import model_names  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

FLASH = 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml'
FLASH_XYZI = 'cfgs/da-ieee-access/centerpoint-pandaset-flash2flash-xyzi.yaml'
NUS = 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes.yaml'
SENSOR_MODELS = '/home/koyama/data/pcseg/render_study/sensor_models.json'
OUT = Path('/home/koyama/data/item73')
D = 'cfgs/da-ieee-access-analysis/item73/'
EDGES = [0, 10, 20, 30, 40, 50, 60, 70, 1000]
BOX_EDGES = [0, 10, 20, 30, 40, 50, 60, 70, 1000]
MIN_TGT_BOXES = 50
CONE_HALF = 30.0
LAT = dict(EL0=-30.67, EL_STEP=1.33, N_LINES=32, AZ_RES=0.332, TOL=0.15)    # HDL-32E: 32 lines, 1.33 deg; 0.332 deg at 20 Hz
LAT_FRAMES = 40
FILL_GATE = 0.90
PITCH = dict(PITCH_DEG=[2.02, 1.08], PITCH_PROB=[0.5579, 0.4421])          # item 34a (factorswap_pandaset/stats.json)
SIZE = {'Car': 1.0135, 'Pedestrian': 0.8833}                               # item 34a

logger = common_utils.create_logger()
DS, MODE, ORIGIN, LAT_SET = None, None, None, set()


def load(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return cfg_from_yaml_file(path, EasyDict())


def build(cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                    workers=0, logger=logger, training=True, model_ontology=cfg.get('ONTOLOGY'))
    ds.data_augmentor.data_augmentor_queue = []
    ds.prepare_data = lambda data_dict: data_dict
    return ds


def origin_in_loader_frame(cfg):
    sm = json.load(open(SENSOR_MODELS))['pandargt']['origin']
    shift = (cfg.DATA_CONFIG.get('SHIFT_COOR', None) or [0, 0, 0])
    return [float(sm[0] + shift[0]), float(sm[1] + shift[1]), float(sm[2] + shift[2])]


def in_cone(xy):
    return (np.abs(np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))) < CONE_HALF) & (xy[:, 0] > 0)


def in_pcr(pts, pcr):
    return ((pts[:, 0] >= pcr[0]) & (pts[:, 0] <= pcr[3]) & (pts[:, 1] >= pcr[1]) & (pts[:, 1] <= pcr[4])
            & (pts[:, 2] >= pcr[2]) & (pts[:, 2] <= pcr[5]))


def lattice_fill(pts, sub):
    """(covered, filled) counts over cells with median range 10-50 m, and P's kept mask."""
    k, azb, dev = ls.lattice_geometry(pts, sub)
    d = np.asarray(pts[:, :3], dtype=np.float64) - np.asarray(sub['ORIGIN'])
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    rng = np.linalg.norm(d, axis=1)
    ok = (k >= 0) & (np.abs(az) <= CONE_HALF)
    if not ok.any():
        return 0, 0, ls.lattice_keep_mask(pts, sub)
    signed = el[ok] - (float(sub['EL0']) + k[ok] * float(sub['EL_STEP']))
    cell = k[ok] * 100000 + (azb[ok] - azb.min())
    u, inv = np.unique(cell, return_inverse=True)
    med = np.array([np.median(rng[ok][inv == j]) for j in range(len(u))])
    filled, below, above = (np.zeros(len(u), dtype=bool) for _ in range(3))
    np.logical_or.at(filled, inv, dev[ok] <= sub['TOL'])
    np.logical_or.at(below, inv, signed <= 0)
    np.logical_or.at(above, inv, signed >= 0)
    covered = filled | (below & above)
    sel = covered & (med >= 10) & (med <= 50)
    return int(sel.sum()), int((filled & sel).sum()), ls.lattice_keep_mask(pts, sub)


def frame_stats(i):
    d = DS[i]
    pts, boxes = d['points'], d.get('gt_boxes', None)
    pcr = DS.point_cloud_range
    m = in_pcr(pts, pcr) & in_cone(pts[:, :2])
    out = {'density': np.histogram(np.hypot(pts[m, 0], pts[m, 1]), bins=EDGES)[0].tolist()}
    radii, out_of_cone = [], 0
    if boxes is not None and len(boxes):
        names = model_names(d['gt_names'], DS.map_ontology_dataset_to_model)
        n = oracle_counts(pts, boxes)
        inr = (boxes[:, 0] >= pcr[0]) & (boxes[:, 0] <= pcr[3]) & (boxes[:, 1] >= pcr[1]) & (boxes[:, 1] <= pcr[4])
        car = (names == 'Car') & (n >= 1) & inr
        cone = in_cone(boxes[:, :2])
        radii = np.hypot(boxes[car & cone, 0], boxes[car & cone, 1]).tolist()
        out_of_cone = int((car & ~cone).sum())
    out['car_r'], out['car_out_of_cone'] = radii, out_of_cone
    if MODE == 'flash' and i in LAT_SET:
        sub = dict(LAT, ORIGIN=ORIGIN)
        cov, fil, keep = lattice_fill(pts, sub)
        mk = keep & m
        out['lattice'] = {'covered': cov, 'filled': fil, 'p_points': int(keep.sum()),
                          'p_density': np.histogram(np.hypot(pts[mk, 0], pts[mk, 1]), bins=EDGES)[0].tolist()}
    return out


def _init_worker():
    import torch
    torch.set_num_threads(1)


def run(mode, path, stride, workers):
    global DS, MODE, ORIGIN, LAT_SET
    cfg = load(path)
    assert cfg.DATA_CONFIG.get('TRAIN_FACTOR_SWAP', None) is None, 'measured on the oracle'
    DS, MODE = build(cfg), mode
    ORIGIN = origin_in_loader_frame(cfg) if mode == 'flash' else None
    idx = list(range(0, len(DS), stride))
    LAT_SET = set(np.linspace(0, len(DS) - 1, LAT_FRAMES).astype(int).tolist()) if mode == 'flash' else set()
    idx = sorted(set(idx) | LAT_SET)
    print('%s: %s, %d TRAIN frames, reading %d' % (mode, path, len(DS), len(idx)), flush=True)
    with mp.get_context('fork').Pool(workers, initializer=_init_worker) as pool:
        res = list(pool.imap(frame_stats, idx, chunksize=8))
    dens = np.array([r['density'] for r in res], dtype=np.float64)
    out = {'config': path, 'frames': len(idx), 'train_frames': len(DS),
           'density_mean_per_frame': dens.mean(axis=0).tolist(),
           'car_hist': np.histogram([x for r in res for x in r['car_r']], bins=BOX_EDGES)[0].tolist(),
           'car_out_of_cone': int(sum(r['car_out_of_cone'] for r in res)), 'stride': stride}
    if mode == 'flash':
        lat = [r['lattice'] for r in res if 'lattice' in r]
        cov, fil = sum(x['covered'] for x in lat), sum(x['filled'] for x in lat)
        out['origin_loader_frame'] = ORIGIN
        out['lattice'] = {'frames': len(lat), 'covered_cells_10_50m': cov, 'filled_cells_10_50m': fil,
                          'fill': fil / max(cov, 1), 'p_points_per_frame': float(np.mean([x['p_points'] for x in lat])),
                          'p_density_mean_per_frame': np.mean([x['p_density'] for x in lat], axis=0).tolist(),
                          'params': dict(LAT)}
    return out


def measure(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    gt = run('flash', FLASH, 2, workers)
    nus = run('nuscenes', NUS, 10, workers)
    rg, rn = np.asarray(gt['density_mean_per_frame']), np.asarray(nus['density_mean_per_frame'])
    rate = np.where(rg > 0, np.minimum(1.0, rn / np.maximum(rg, 1e-12)), 1.0)
    th, nh = np.asarray(gt['car_hist'], dtype=np.float64), np.asarray(nus['car_hist'], dtype=np.float64)
    pt, pn = th / th.sum(), nh / nh.sum()
    trusted = th >= MIN_TGT_BOXES
    ratio = np.where(th > 0, pn / np.maximum(pt, 1e-12), 1.0)
    keep = np.minimum(1.0, ratio / ratio[trusted].max())
    out = {'design': 'experiments_md 20261003_05 §5 item 73 (fixed 2026-11-29 01:52 JST)', 'edges': EDGES,
           'box_edges': BOX_EDGES, 'cone_half_deg': CONE_HALF, 'pandargt': gt, 'nuscenes': nus,
           'density': {'rate': rate.tolist(), 'kept_share': float((rg * rate).sum() / rg.sum())},
           'label_range': {'keep': keep.tolist(), 'trusted': trusted.tolist(),
                           'kept_share_of_pandargt_cars': float((pt * keep).sum())},
           'lattice_gate': {'fill': gt['lattice']['fill'], 'gate': FILL_GATE, 'passed': gt['lattice']['fill'] >= FILL_GATE}}
    p = OUT / 'stats.json'
    json.dump(out, open(p, 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('density', 'label_range', 'lattice_gate')}, indent=1))
    print('in-cone points per frame per bin: PandarGT %s | nuScenes %s | P %s' % (
        np.round(rg, 1).tolist(), np.round(rn, 1).tolist(), np.round(gt['lattice']['p_density_mean_per_frame'], 1).tolist()))
    print('Car boxes in the cone per bin: PandarGT %s (+%d trained outside the cone) | nuScenes %s' % (
        gt['car_hist'], gt['car_out_of_cone'], nus['car_hist']))
    print('wrote %s' % p)


HEAD = '''# ANALYSIS training row, item 73 (experiments_md 20261003_05 §5, design fixed 2026-11-29 01:52 JST, approved that day): the
# PandarGT (flash) oracle R1's recipe (29328 / 29603: 115 epochs, 1 GPU, batch 6) with ONE factor of its TRAINING data at
# the nuScenes value, training only (TRAIN_FACTOR_SWAP on DATA_CONFIG; loader_factor_swap), scored in-run on UNPERTURBED
# flash val in the 60-deg cone (DATA_CONFIG_TAR is centerpoint-pandaset-flash2flash.yaml's), rule A by the CPU successor.
# Term = AP(R1) - AP(this row) at the same seed, Car BEV R40 IoU 0.7; readings in T05 item 73. Target TRAIN labels train
# this row: labelled analysis, never a method. Generated by analysis/item73_flash_stats.py configs from
# /home/koyama/data/item73/stats.json.
'''


def configs():
    s = json.load(open(OUT / 'stats.json'))
    org = s['pandargt']['origin_loader_frame']
    lat = dict(ORIGIN=[round(v, 4) for v in org], **LAT)
    rows = {
        'c1-density': ('row 1, density (C1): keep a point with RATE[b] of its horizontal-radius bin, RATE = min(1, nuScenes '
                       '/ PandarGT in-cone points per frame per bin)', FLASH,
                       {'RANGE_KEEP': {'EDGES': EDGES, 'RATE': [round(v, 4) for v in s['density']['rate']]}}),
        'p-lattice': ('row 2, lattice P: nuScenes\' 32 lines x 0.332 deg by geometry about the fitted PandarGT origin; '
                      'per cell the point nearest its line within TOL', FLASH, {'LATTICE_THIN': lat}),
        'l-latcount': ('row 3, lattice twin L: P\'s per-bin count of the same frame, drawn at random from the unthinned '
                       'cloud; lattice term = L - P', FLASH, {'LATTICE_COUNT': dict(lat, EDGES=EDGES)}),
        'r5-pitch': ('row 4, pitch: points and boxes pitched together about the fitted PandarGT origin by item 34a\'s '
                     'angles (nuScenes Boston / Singapore forward ground slope minus PandaSet\'s)', FLASH,
                     dict(PITCH, PIVOT=lat['ORIGIN'])),
        'r6-labelsize': ('row 5, box scale: GT dims x item 34a\'s nuScenes / PandaSet median isotropic scale, bottom '
                         'kept, points untouched; seed 666 only unless |term| >= 2', FLASH, {'GT_DIM_SCALE': SIZE}),
        'r7-labelrange': ('row 6, labelled range: Car boxes IGNORE (-99) per 10 m bin so the supervised in-cone Car range '
                          'histogram matches nuScenes\' in-cone one (item 24\'s KEEP rule)', FLASH,
                          {'GT_IGNORE_BY_RANGE': {'CLASS': 'Car', 'EDGES': BOX_EDGES,
                                                  'KEEP': [round(v, 4) for v in s['label_range']['keep']]}}),
        'r9-bg050': ('row 7, background: points outside every box (enlarged 0.25 m) kept at 1/2; matched-cut check',
                     FLASH, {'REGION_THIN': {'SIDE': 'background', 'KEEP': 0.5}, 'BOX_MARGIN': 0.25}),
        'imap': ('row 8, intensity (item 72\'s arm): training intensity mapped onto nuScenes\' per-range-ring '
                 'distribution, on the x, y, z, intensity oracle O^i (centerpoint-pandaset-flash2flash-xyzi.yaml)',
                 FLASH_XYZI, {'INTENSITY_MAP': {'TABLES': '/storage/intensity_tables/nuscenes2pandagt_rings.npz'}}),
    }
    os.makedirs(D, exist_ok=True)
    import yaml
    for name, (what, base, swap) in rows.items():
        body = {'DATA_CONFIG': {'TRAIN_FACTOR_SWAP': swap}}
        text = HEAD + '# This arm: %s.\n_BASE_CONFIG_: %s\n' % (what, base) + yaml.safe_dump(body, sort_keys=False,
                                                                                            default_flow_style=None)
        with open(D + 'centerpoint-item73-%s.yaml' % name, 'w') as f:
            f.write(text)
        print('wrote', D + 'centerpoint-item73-%s.yaml' % name)
    with open(D + 'centerpoint-item73-evalbg050.yaml', 'w') as f:
        f.write('# EVAL-ONLY twin (item 73, the row-7 matched-cut check, as item 34 / 31b): flash val in the cone with the '
                'points\n# outside every GT box enlarged by 0.25 m kept at 1/2. Score R1 AND each r9-bg050 row with it: '
                'R9_cut >= O_cut + 2\n# means the training cut leaks the box positions and the row is dropped.\n'
                '_BASE_CONFIG_: %s\nDATA_CONFIG_TAR:\n  EVAL_OSENS2:\n    REGION_THIN: {SIDE: background, KEEP: 0.5}\n'
                '    BOX_MARGIN: 0.25\n' % FLASH)
    print('wrote', D + 'centerpoint-item73-evalbg050.yaml')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['measure', 'configs'])
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    measure(a.workers) if a.cmd == 'measure' else configs()


if __name__ == '__main__':
    main()
