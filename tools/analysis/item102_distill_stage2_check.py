"""Item 102 pre-launch checks (experiments_md 20261003_05 §5 item 102): LiDAR Distillation stage 2 on Waymo -> nuScenes,
centerpoint-distill-stage2-waymo2nuscenes against stage 1 (centerpoint-distill-waymo2nuscenes, job 27811). CPU.

    python analysis/item102_distill_stage2_check.py <n_frames> [n_identity_frames]

1. resolved configs: the two differ only in DATA_CONFIG.BEAM_DISTILL's BEAM_RATIO / BIN_RATIO / TEACHER_* keys;
2. ring labels on real frames: 64 TOP rows; the student's rows are every 4th declared beam, the teacher's every 2nd; TOP
   points kept by each; the student's line spacing in the car band (nuScenes 1.33 deg);
3. identity (checklist rule 8, >= 40 frames): with the same random state, stage 2's TEACHER stream equals stage 1's STUDENT
   stream point for point (as sets; the processor shuffles) and in gt_boxes;
4. points per stream; every student point is a teacher point; Car training boxes with 0 points in each stream (shared
   gt_boxes, as in the port);
5. loader seconds per (student, teacher) sample.
Exit 1 if 1, 2 or 3 fails.
"""
import pickle
import random
import sys
import time

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402
from pcdet.utils.beam_downsample_utils import generate_mask  # noqa: E402

S1 = 'cfgs/da-ieee-access/centerpoint-distill-waymo2nuscenes.yaml'
S2 = 'cfgs/da-ieee-access/centerpoint-distill-stage2-waymo2nuscenes.yaml'


def load(path):
    cfg = EasyDict()
    cfg_from_yaml_file(path, cfg)
    return cfg


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + '.'))
        else:
            out[prefix + k] = v
    return out


def dataset(cfg):
    ds, _, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False,
                                workers=0, logger=common_utils.create_logger(), training=True,
                                model_ontology=cfg.get('ONTOLOGY'))
    return ds


def item(ds, i, seed):
    np.random.seed(seed)
    random.seed(seed)
    return ds[i]


def as_set(points):
    p = np.asarray(points, dtype=np.float64)
    return p[np.lexsort(p.T[::-1])]


def main():
    n = int(sys.argv[1])
    n_id = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    fails = []
    c1, c2 = load(S1), load(S2)
    f1, f2 = flat(c1), flat(c2)
    skip = {'_BASE_CONFIG_'}
    diff = sorted(k for k in set(f1) | set(f2) if k not in skip and f1.get(k, '<absent>') != f2.get(k, '<absent>'))
    expected = {'DATA_CONFIG.BEAM_DISTILL.BEAM_RATIO', 'DATA_CONFIG.BEAM_DISTILL.BIN_RATIO',
                'DATA_CONFIG.BEAM_DISTILL.TEACHER_BEAM_RATIO', 'DATA_CONFIG.BEAM_DISTILL.TEACHER_BIN_RATIO'}
    print('1. resolved config keys that differ from stage 1: %s' % ', '.join(
        '%s %s -> %s' % (k, f1.get(k, '<absent>'), f2.get(k, '<absent>')) for k in diff))
    if set(diff) != expected:
        fails.append('1 (config diff %s)' % sorted(set(diff) ^ expected))
    bd = c2.DATA_CONFIG.BEAM_DISTILL
    ds1, ds2 = dataset(c1), dataset(c2)
    assert len(ds1.infos) == len(ds2.infos)
    calib = pickle.load(open(bd.TOP_CALIB, 'rb'))
    step = max(1, len(ds2.infos) // n)
    idx = list(range(0, len(ds2.infos), step))[:n]
    ok_rows = ok_s = ok_t = 0
    kept_s, kept_t, gap = [], [], []
    for i in idx:
        info = ds2.infos[i]
        _, lab = ds2.get_lidar_with_ring_labels(info)
        top = lab >= 0
        ok_rows += len(np.unique(lab[top])) == 64
        phi = np.arange(len(lab), dtype=np.float64)          # azimuth order only matters within a ring for BIN_RATIO
        ms = generate_mask(phi, lab, bd.NUM_BEAMS, bd.BEAM_RATIO, 1)
        mt = generate_mask(phi, lab, bd.NUM_BEAMS, bd.TEACHER_BEAM_RATIO, 1)
        ok_s += set(np.unique(lab[ms])) == set(range(0, 64, bd.BEAM_RATIO))
        ok_t += set(np.unique(lab[mt])) == set(range(0, 64, bd.TEACHER_BEAM_RATIO))
        kept_s.append(ms.sum() / max(top.sum(), 1) / bd.BIN_RATIO)
        kept_t.append(mt.sum() / max(top.sum(), 1) / bd.TEACHER_BIN_RATIO)
        inc = np.degrees(np.sort(calib[info['point_cloud']['lidar_sequence']]['inclinations']))
        k = inc[sorted(set(np.unique(lab[ms])))]
        band = (k[:-1] >= -5.4) & (k[1:] <= -0.5)
        gap += list(np.diff(k)[band])
    print('2. %d frames: 64 TOP rows %d/%d; student rows every %dth declared beam %d/%d; teacher rows every %dnd %d/%d; '
          'TOP points kept: student %.3f, teacher %.3f; student line spacing in the car band %.2f-%.2f deg (nuScenes 1.33)'
          % (len(idx), ok_rows, len(idx), bd.BEAM_RATIO, ok_s, len(idx), bd.TEACHER_BEAM_RATIO, ok_t, len(idx),
             np.median(kept_s), np.median(kept_t), np.min(gap), np.max(gap)))
    if not (ok_rows == ok_s == ok_t == len(idx)):
        fails.append('2')
    same_pts = same_box = 0
    id_frames = idx[:n_id] if len(idx) >= n_id else list(range(0, len(ds2.infos), max(1, len(ds2.infos) // n_id)))[:n_id]
    for i in id_frames:
        s1, _ = item(ds1, i, 1000 + i)
        _, t2 = item(ds2, i, 1000 + i)
        same_pts += np.array_equal(as_set(s1['points']), as_set(t2['points']))
        same_box += np.array_equal(s1['gt_boxes'], t2['gt_boxes'])
    print('3. identity over %d frames: stage-2 teacher == stage-1 student points %d/%d, gt_boxes %d/%d'
          % (len(id_frames), same_pts, len(id_frames), same_box, len(id_frames)))
    if not (same_pts == same_box == len(id_frames)):
        fails.append('3')
    ns, nt, inside, tot, emp_s, emp_t = [], [], 0, 0, 0, 0
    fr = idx[:min(len(idx), 100)]
    t0 = time.time()
    for i in fr:
        s, t = item(ds2, i, 2000 + i)
        ns.append(len(s['points']))
        nt.append(len(t['points']))
        tset = {tuple(p) for p in np.round(t['points'][:, :3], 4)}
        inside += all(tuple(p) in tset for p in np.round(s['points'][:, :3], 4))
        b = s['gt_boxes']
        b = b[b[:, 7] == 1] if len(b) else b
        if not len(b):
            continue
        for d, acc in ((s, 's'), (t, 't')):
            c = roiaware_pool3d_utils.points_in_boxes_cpu(d['points'][:, :3].astype(np.float32),
                                                          b[:, :7].astype(np.float32)).sum(1)
            if acc == 's':
                emp_s += int((c == 0).sum())
            else:
                emp_t += int((c == 0).sum())
        tot += len(b)
    dt = (time.time() - t0) / len(fr)
    print('4. points per sample after the processor: student %.0f, teacher %.0f (ratio %.3f); student inside teacher %d/%d; '
          'Car training boxes with 0 points: student %d/%d = %.3f, teacher %d/%d = %.3f'
          % (np.mean(ns), np.mean(nt), np.mean(ns) / np.mean(nt), inside, len(fr), emp_s, tot, emp_s / max(tot, 1),
             emp_t, tot, emp_t / max(tot, 1)))
    print('5. loader seconds per (student, teacher) sample: %.3f' % dt)
    print('RESULT: %s' % ('ALL PASS' if not fails else 'FAIL ' + ', '.join(fails)))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
