"""Item 132 B2 gates on real frames, before any GPU job (experiments_md T05 §5 item 132 B2; bug-prevention rules 4 and 8).

Waymo source (the DTS Waymo start's DATA_CONFIG, training mode), N train frames spread over the split:
  - rows: TOP recovers 64 rows with a strict match (waymo_rings.top_beam_ids), every side point lies within 0.01 deg of
    its row's inclination, TOP labels in [0, 64) and side labels in [0, 200);
  - identity: keep probability 1 for every row index returns exactly get_lidar's cloud;
  - the release's 200 probabilities: the kept fraction per lidar block, summed over the frames, against its expectation
    (the mean keep probability of the block's points' rows), within 10 %.
nuScenes target (the DTS W->N DATA_CONFIG_TAR, training mode), N train frames:
  - identity: up-sampling probability 0 returns exactly get_lidar_with_sweeps(index, 1), no flag up;
  - probability 0.5: the unflagged points equal the identity cloud, in order; every frame gains points;
  - evaluation mode reads no up-sampled frame.
Prints one block per dataset and exits 1 if a check fails.

    python analysis/item132_b2_gates.py <dts start cfg> <dts w2n cfg> [n_frames]
"""
import copy
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _init_path  # noqa: E402,F401


def build(data_cfg, class_names, ontology):
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils
    ds, _, _ = build_dataloader(data_cfg, class_names, batch_size=1, dist=False, workers=0,
                                logger=common_utils.create_logger(), training=True, model_ontology=ontology)
    return ds


def waymo_gate(cfg, n, fails):
    import numpy as np
    from pcdet.datasets.waymo import waymo_rings as wr
    ds = build(cfg.DATA_CONFIG, cfg.CLASS_NAMES, cfg.get('ONTOLOGY', None))
    bd = cfg.DATA_CONFIG.TRAIN_BEAM_DOWNSAMPLE
    probs = np.asarray([float(p) for p in bd.BEAM_PROB])
    side_all = pickle.load(open(bd.SIDE_CALIB, 'rb'))
    rng = np.random.default_rng(0)
    idx = [i * len(ds.infos) // n for i in range(n)]
    kept = np.zeros(5)
    expect = np.zeros(5)
    total = np.zeros(5)
    top_rows, side_res, shared = [], [], []
    for i in idx:
        info = ds.infos[i]
        seq, sidx = info['point_cloud']['lidar_sequence'], info['point_cloud']['sample_idx']
        counts = np.asarray(info['num_points_of_each_lidar']).astype(np.int64)
        raw = ds._raw_frame(info)
        top = ds._top_calibration(bd.TOP_CALIB)[seq]
        side = side_all[seq]
        label, diag = wr.lidar_row_labels(raw, counts, top, side, return_diag=True)
        top_rows.append(diag['top']['rows'])
        side_res.append(max(diag['side_max_resid_deg']))
        if not (diag['top']['rows'] == 64 and diag['top']['strict']):
            fails.append('Waymo frame %d: TOP rows %s strict %s' % (i, diag['top']['rows'], diag['top']['strict']))
        if max(diag['side_max_resid_deg']) >= 0.01:
            fails.append('Waymo frame %d: side residual %.4f deg' % (i, max(diag['side_max_resid_deg'])))
        ends = np.cumsum(counts)
        starts = ends - counts
        if counts[0] and not (label[:counts[0]].min() >= 0 and label[:counts[0]].max() < 64):
            fails.append('Waymo frame %d: TOP labels outside [0, 64)' % i)
        if len(label) > counts[0] and not (label[counts[0]:].min() >= 0 and label[counts[0]:].max() < 200):
            fails.append('Waymo frame %d: side labels outside [0, 200)' % i)
        base = ds.get_lidar(seq, sidx, counts)
        ident = wr.beam_drop_points(raw, counts, top, side, np.ones(200), rng)
        if not (ident.dtype == base.dtype and np.array_equal(ident, base)):
            fails.append('Waymo frame %d: keep probability 1 differs from get_lidar' % i)
        nlz = raw[:, 5] == -1
        keep = wr.beam_drop_keep(label, probs, rng) & nlz
        for k in range(5):
            sl = slice(starts[k], ends[k])
            kept[k] += keep[sl].sum()
            expect[k] += probs[label[sl][nlz[sl]]].sum()
            total[k] += nlz[sl].sum()
        side_lab = label[counts[0]:][nlz[counts[0]:]]
        shared.append(float((side_lab < 64).mean()) if len(side_lab) else 0.0)
    ratio = kept / np.maximum(expect, 1)
    for k, name in enumerate(['TOP', 'FRONT', 'SIDE_LEFT', 'SIDE_RIGHT', 'REAR']):
        if expect[k] > 1000 and abs(ratio[k] - 1) > 0.10:
            fails.append('Waymo %s: kept / expected %.3f' % (name, ratio[k]))
    print('Waymo: %d frames; TOP rows %s; max side residual %.5f deg; side points on rows < 64 (sharing TOP flags) %.3f'
          % (len(idx), sorted(set(top_rows)), max(side_res), float(np.mean(shared))))
    print('Waymo kept / expected per lidar (release probabilities): %s; expected keep fraction %s' % (
        np.round(ratio, 3).tolist(), np.round(expect / np.maximum(total, 1), 3).tolist()))


def nuscenes_gate(cfg, n, fails):
    import numpy as np
    ds = build(cfg.DATA_CONFIG_TAR, cfg.CLASS_NAMES, cfg.get('ONTOLOGY', None))
    v = ds._dts_upsample_cfg()
    assert v is not None, 'the W->N config has no DTS_VIEWS upsample on its target'
    v0 = copy.deepcopy(v)
    v0.BEAM_PROB = 0.0
    idx = [i * len(ds.infos) // n for i in range(n)]
    gains = []
    np.random.seed(0)
    for i in idx:
        base = ds.get_lidar_with_sweeps(i, max_sweeps=1)
        p0, f0 = ds.get_lidar_dts_upsample(i, v0)
        if not (p0.dtype == base.dtype and np.array_equal(p0, base) and not f0.any()):
            fails.append('nuScenes frame %d: probability 0 differs from get_lidar_with_sweeps' % i)
        p, f = ds.get_lidar_dts_upsample(i, v)
        if not np.array_equal(p[f == 0], base):
            fails.append('nuScenes frame %d: the unflagged points are not the original frame' % i)
        if f.sum() == 0:
            fails.append('nuScenes frame %d: no point added' % i)
        gains.append(len(p) / len(base))
    ds.training = False
    if ds._dts_upsample_cfg() is not None:
        fails.append('nuScenes: evaluation mode would read an up-sampled frame')
    print('nuScenes: %d frames; points up / original mean %.3f (min %.3f, max %.3f)' % (
        len(idx), np.mean(gains), np.min(gains), np.max(gains)))


def main():
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    start_cfg, st_cfg = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    fails = []
    waymo_gate(cfg_from_yaml_file(start_cfg, EasyDict()), n, fails)
    nuscenes_gate(cfg_from_yaml_file(st_cfg, EasyDict()), n, fails)
    print('GATES ' + ('PASS' if not fails else 'FAIL: ' + '; '.join(fails[:20])))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
