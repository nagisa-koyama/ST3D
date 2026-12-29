"""Item 121's checks of the Lyft-64 lattice row P before any GPU row (experiments_md 20261003_05 §5 item 121). CPU only.

    python analysis/item121_p_check.py <P cfg> <oracle cfg> <out.json> [--frames 48] [--l_cfg <L cfg>]
        [--block LYFT_40BEAM --platform 40]   (item 127: one platform of two-platform configs, the same entry in each)

On `--frames` strided frames of P's training set (the kept list), in training mode:
1. identity of the key (bug-prevention rule 8, the RING_PATTERN analogue: the key has no identity setting): with
   prepare_data bypassed, P's loader output equals the oracle loader's raw cloud of the same frame masked by
   lyft_ring_pattern.ring_pattern_keep at the same random state, shifted by SHIFT_COOR, exactly; gt_boxes and gt_names
   equal the oracle loader's exactly;
2. the pattern on P's frames: kept rings per frame, kept point share, median elevation gap of the kept rings (nuScenes'
   lattice 1.33 deg), kept elevation range against HDL-32E's -30.67 .. +10.67 deg; with TARGET_FOV_DEG, the rings the
   lattice keeps over 200 phases equal lyft_ring_pattern.rings_in_fov on every frame (the set L's RING_FOV_CUT keeps);
   with --l_cfg, L's loader output equals the oracle's raw cloud masked by ring_fov_cut_keep, shifted, labels equal;
3. targets through the full pipeline (augmentation on, the same seed for P and the oracle; rule 4): Car / Pedestrian /
   Cyclist boxes per frame after the recount, points per Car box, points per frame in the voxel grid.
Exit 1 if check 1 (P or L) fails on any frame; the field-of-view set is reported. No label beyond what the training loader reads.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _init_path  # noqa: F401,E402
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets.point_calibration import source_data_config  # noqa: E402
from pcdet.datasets.lyft import lyft_ring_pattern as RP  # noqa: E402
from pcdet.datasets.lyft import lyft_rings as LR  # noqa: E402
from pcdet.datasets.lyft.lyft_dataset import LyftDataset  # noqa: E402

CLASSES = ('Car', 'Pedestrian', 'Cyclist')


class _Log:
    def info(self, *a, **k):
        print(*a, flush=True)

    warning = info


def dataset(cfg_path, training=True, block=None):
    cfg = cfg_from_yaml_file(cfg_path, EasyDict())
    ds = LyftDataset(dataset_cfg=source_data_config(cfg, block), class_names=cfg.CLASS_NAMES, training=training, root_path=None,
                     logger=_Log(), model_ontology=cfg.get('ONTOLOGY'))
    return cfg, ds


def in_grid(points, pcr):
    p = points[:, :3]
    return int(np.sum(np.all((p >= pcr[:3]) & (p < pcr[3:]), axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('p_cfg')
    ap.add_argument('oracle_cfg')
    ap.add_argument('out')
    ap.add_argument('--frames', type=int, default=48)
    ap.add_argument('--l_cfg', default=None)
    ap.add_argument('--block', default=None, help='DATA_CONFIGS entry taken from every config (item 127)')
    ap.add_argument('--platform', default='64', choices=['40', '64'])
    a = ap.parse_args()
    cfg_p, P = dataset(a.p_cfg, block=a.block)
    _, O = dataset(a.oracle_cfg, block=a.block)
    Lds = dataset(a.l_cfg, block=a.block)[1] if a.l_cfg else None
    if Lds is not None:
        assert Lds.ring_fov_cut_cfg is not None and [i['lidar_path'] for i in Lds.infos] == [i['lidar_path'] for i in P.infos]
    fov_same = []
    rp = P.ring_pattern_cfg
    assert rp is not None and str(rp.get('PLATFORM', '40')) == a.platform, 'not a Lyft-%s RING_PATTERN config' % a.platform
    assert str(P.dataset_cfg.get('LIDAR_CONFIG', '')) == a.platform == str(O.dataset_cfg.get('LIDAR_CONFIG', a.platform))
    assert O.ring_pattern_cfg is None, 'the oracle config must not thin'
    rp_fov = rp.get('TARGET_FOV_DEG', None)
    o_index = {Path(i['lidar_path']).stem: k for k, i in enumerate(O.infos)}
    stride = max(1, len(P.infos) // a.frames)
    idx = list(range(0, len(P.infos), stride))[:a.frames]
    shift = np.array(P.dataset_cfg.get('SHIFT_COOR', [0, 0, 0]), np.float32)
    pcr = np.asarray(P.point_cloud_range)
    print('P %d frames, oracle %d; checking %d (stride %d)' % (len(P.infos), len(O.infos), len(idx), stride), flush=True)
    recs, fails = [], []
    for n, k in enumerate(idx):
        stem = Path(P.infos[k]['lidar_path']).stem
        ko = o_index[stem]
        with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
            np.random.seed(1000 + n)
            dp = P[k]
            do = O[ko]
        raw = O.get_lidar_with_sweeps(ko, max_sweeps=1)
        np.random.seed(1000 + n)
        keep = RP.ring_pattern_keep(stem, raw, P._ring_cache[stem], rp)
        entry = P._ring_cache[stem]
        ok_pts = (dp['points'].shape == (int(keep.sum()), raw.shape[1])
                  and np.array_equal(dp['points'][:, :3], raw[keep, :3] + shift)
                  and np.array_equal(dp['points'][:, 3:], raw[keep, 3:])
                  and np.array_equal(do['points'][:, :3], raw[:, :3] + shift))
        ok_lab = np.array_equal(dp['gt_boxes'], do['gt_boxes']) and list(dp['gt_names']) == list(do['gt_names'])
        ok_l = True
        if Lds is not None:
            with mock.patch.object(LyftDataset, 'prepare_data', side_effect=lambda data_dict: data_dict):
                dl = Lds[k]
            kl = RP.ring_fov_cut_keep(stem, raw, Lds._ring_cache[stem], Lds.ring_fov_cut_cfg)
            ok_l = (np.array_equal(dl['points'][:, :3], raw[kl, :3] + shift) and np.array_equal(dl['gt_boxes'], do['gt_boxes'])
                    and list(dl['gt_names']) == list(do['gt_names']))
        if not (ok_pts and ok_lab and ok_l):
            fails.append({'stem': stem, 'points': bool(ok_pts), 'labels': bool(ok_lab), 'l_loader': bool(ok_l)})
        if rp_fov is not None:
            lev_e = np.asarray(P._ring_cache[stem]['lev'], dtype=np.float64)
            union = set()
            for pv in np.linspace(0.0, 1.0, 200, endpoint=False):
                union |= set(LR.ring_pattern_mask(np.zeros((1, 3)), np.zeros(1, np.int64), lev_e, float(rp['SPACING_DEG']),
                                                  float(rp['AZ_RES_DEG']), pv, 0.5, rp_fov)[1].tolist())
            fov_same.append(union == set(RP.rings_in_fov(lev_e, rp_fov, float(rp['SPACING_DEG'])).tolist()))
        lev = np.asarray(entry['lev'])
        ring = RP.ring_ids(entry['counts'])
        kr = np.unique(ring[keep])
        # 3: the full pipeline, P and the oracle at the same seed
        np.random.seed(5000 + n)
        fp = P[k]
        np.random.seed(5000 + n)
        fo = O[ko]
        def per_class(d):
            lab = d['gt_boxes'][:, 7].astype(int) if len(d['gt_boxes']) else np.zeros(0, int)
            return {c: int(np.sum(lab == i + 1)) for i, c in enumerate(CLASSES)}
        def car_pts(d):
            from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
            b = d['gt_boxes']
            car = b[b[:, 7] == 1][:, :7] if len(b) else np.zeros((0, 7), np.float32)
            if not len(car):
                return []
            return roiaware_pool3d_utils.points_in_boxes_cpu(d['points'][:, :3], car).sum(1).tolist()
        recs.append({'stem': stem, 'n_raw': int(len(raw)), 'kept': int(keep.sum()), 'kept_share': float(keep.mean()),
                     'kept_rings': int(len(kr)),
                     'kept_gap_deg': float(np.median(np.abs(np.diff(np.sort(lev[kr]))))) if len(kr) > 1 else None,
                     'kept_lev': [float(lev[kr].min()), float(lev[kr].max())] if len(kr) else None,
                     'p_boxes': per_class(fp), 'o_boxes': per_class(fo),
                     'p_car_pts': car_pts(fp), 'o_car_pts': car_pts(fo),
                     'p_points_in_grid': in_grid(fp['points'], pcr), 'o_points_in_grid': in_grid(fo['points'], pcr)})
        print('%2d %s kept %d / %d (%.3f), %d rings, gap %.3f, %s; boxes P %s O %s' % (
            n, stem, keep.sum(), len(raw), keep.mean(), len(kr), recs[-1]['kept_gap_deg'] or -1,
            'OK' if ok_pts and ok_lab else 'FAIL', recs[-1]['p_boxes'], recs[-1]['o_boxes']), flush=True)

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None
    summ = {'p_cfg': a.p_cfg, 'oracle_cfg': a.oracle_cfg, 'l_cfg': a.l_cfg, 'block': a.block, 'platform': a.platform,
            'frames': len(recs), 'identity_failures': fails,
            'identity_pass': not fails, 'target_fov_deg': None if rp_fov is None else list(rp_fov),
            'fov_lattice_rings_equal_fov_cut_rings': [int(sum(fov_same)), len(fov_same)],
            'kept_rings_hist': {str(k): int(v) for k, v in zip(*np.unique([r['kept_rings'] for r in recs],
                                                                          return_counts=True))},
            'kept_share_mean': float(np.mean([r['kept_share'] for r in recs])),
            'kept_gap_median_deg': med([r['kept_gap_deg'] for r in recs]),
            'kept_lev_range_deg': [float(min(r['kept_lev'][0] for r in recs if r['kept_lev'])),
                                   float(max(r['kept_lev'][1] for r in recs if r['kept_lev']))],
            'hdl32e_fov_deg': [-30.67, 10.67],
            'boxes_per_frame': {w: {c: float(np.mean([r[w + '_boxes'][c] for r in recs])) for c in CLASSES}
                                for w in ('p', 'o')},
            'car_pts_median': {w: med([x for r in recs for x in r[w + '_car_pts']]) for w in ('p', 'o')},
            'car_boxes_under_5_pts_share': {w: float(np.mean([x < 5 for r in recs for x in r[w + '_car_pts']]))
                                            for w in ('p', 'o')},
            'points_in_grid_mean': {w: float(np.mean([r[w + '_points_in_grid'] for r in recs])) for w in ('p', 'o')},
            'records': recs}
    json.dump(summ, open(a.out, 'w'), indent=1)
    print('SUMMARY', json.dumps({k: v for k, v in summ.items() if k != 'records'}), flush=True)
    sys.exit(0 if not fails else 1)   # the field-of-view set is reported (one cache frame holds ring 1 at 11.40 deg)


if __name__ == '__main__':
    main()
