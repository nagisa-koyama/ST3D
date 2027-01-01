"""Pre-launch checks of item 194's control, whole beams drawn at random at the scan-pattern row's density (experiments_md
20261003_05 §5 item 194). CPU, Waymo TRAIN, source labels only.

    python analysis/item194_random_rows_check.py <old waymo_rings.py> <frames> <draws> <out.json>

A. identity: the scan-pattern row's cloud (ROW_DRAW absent) equals, byte for byte, the one of the old module given
   (`git show 086dc9c:pcdet/datasets/waymo/waymo_rings.py`), same random state, 40 frames;
B. kept beams: number per draw, gaps between neighbouring kept beams, points per frame, each beam's keep rate against
   its declared probability, lattice arm and random arm on the same frames;
C. what a car gets: beams and points inside each Car training box, per distance, and the share of cars left without a
   point (the recount drops them from the training labels), both arms on the same boxes.
"""
import importlib.util
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from easydict import EasyDict  # noqa: E402
from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets.waymo import waymo_rings as W  # noqa: E402
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

LATTICE = 'cfgs/da-ieee-access/centerpoint-ringpattern-waymo2nuscenes.yaml'
RANDOM = 'cfgs/da-ieee-access-analysis/item194/centerpoint-item194-w2n-randomrows.yaml'
DIST = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 75)]


def load_cfg(path):
    c = EasyDict()
    cfg_from_yaml_file(path, c)
    return c


def arm_masks(beam, col, inc, rp, rng):
    """(keep mask, kept beams) of the lattice arm and of the random arm on one frame, each with its own phases."""
    lat = W.ring_pattern_mask(beam, col, inc, rp.SPACING_DEG, rp.AZ_RES_DEG, rng.random(), rng.random())
    kept = W.random_rows(inc, rp.SPACING_DEG, rng.random(), rng)
    return {'lattice': lat, 'random': W.ring_pattern_mask(beam, col, inc, rp.SPACING_DEG, rp.AZ_RES_DEG, 0.0,
                                                          rng.random(), kept_beams=kept)}


def main(old_path, n, draws, out):
    spec = importlib.util.spec_from_file_location('old_waymo_rings', old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    c = load_cfg(LATTICE)
    rp, rp_r = c.DATA_CONFIG.RING_PATTERN, load_cfg(RANDOM).DATA_CONFIG.RING_PATTERN
    assert rp.get('ROW_DRAW', None) is None and rp_r.ROW_DRAW == 'random'
    ds, _, _ = build_dataloader(dataset_cfg=c.DATA_CONFIG, class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                logger=common_utils.create_logger(), training=True, model_ontology=c.get('ONTOLOGY'))
    calib = pickle.load(open(rp.TOP_CALIB, 'rb'))
    idx = list(range(0, len(ds.infos), max(1, len(ds.infos) // n)))[:n]
    rng = np.random.default_rng(194)
    same = 0
    stats = {a: dict(beams=[], gaps=[], points=[], z=[], cars=[]) for a in ('lattice', 'random')}
    hits = {a: {} for a in stats}
    for j, i in enumerate(idx):
        info = ds.infos[i]
        seq = info['point_cloud']['lidar_sequence']
        raw, cnt = ds._raw_frame(info), np.asarray(info['num_points_of_each_lidar']).astype(int)
        if j < 40:
            a = W.ring_pattern_points(raw, cnt, calib[seq], rp, rng=np.random.RandomState(j))
            b = old.ring_pattern_points(raw, cnt, calib[seq], rp, rng=np.random.RandomState(j))
            same += int(a.tobytes() == b.tobytes())
        top = raw[:cnt[0]]
        beam, col, _, inc, _ = W.top_beam_ids(top[:, :3], calib[seq]['extrinsic'], calib[seq]['inclinations'])
        prob = W.row_keep_probability(inc, rp.SPACING_DEG)
        ok = top[:, 5] == -1
        an = info['annos']
        m = np.asarray(an['name']) == 'Vehicle'
        boxes = np.asarray(an['gt_boxes_lidar'])[m][:, :7].astype(np.float32)
        inside = (roiaware_pool3d_utils.points_in_boxes_cpu(top[:, :3].astype(np.float32), boxes) > 0) if len(boxes) else None
        for _ in range(draws):
            for arm, (keep, kept) in arm_masks(beam, col, inc, rp, rng).items():
                s = stats[arm]
                s['beams'].append(len(kept))
                s['gaps'].extend((-np.diff(np.degrees(inc[np.sort(kept)]))).tolist())
                s['points'].append(int((keep & ok).sum()))
                h = hits[arm].setdefault(seq, [prob, np.zeros(len(inc)), 0])
                h[1][kept] += 1
                h[2] += 1
                if inside is not None:
                    dist = np.hypot(boxes[:, 0], boxes[:, 1])
                    for k in np.flatnonzero((inside & ok).sum(1) > 0):     # cars the full TOP cloud sees
                        sel = inside[k] & ok & keep
                        s['cars'].append((float(dist[k]), int(len(np.unique(beam[sel]))), int(sel.sum())))
        if j % 50 == 0:
            print('frame', j, flush=True)
    print('A. identity of the scan-pattern row with the old module: %d of %d frames' % (same, min(40, len(idx))))
    res = dict(identity=[same, min(40, len(idx))], frames=len(idx), draws=draws)
    for arm, s in stats.items():
        g, cars = np.asarray(s['gaps']), np.asarray(s['cars'])
        want = np.sum([h[0] * h[2] for h in hits[arm].values()], axis=0)
        got = np.sum([h[1] for h in hits[arm].values()], axis=0)
        r = dict(beams=dict(mean=float(np.mean(s['beams'])), values=sorted(set(s['beams']))),
                 points=float(np.mean(s['points'])), points_sd=float(np.std(s['points'])),
                 gap=dict(median=float(np.median(g)), p10=float(np.percentile(g, 10)), p90=float(np.percentile(g, 90)),
                          max=float(g.max()), under_half=float(np.mean(g < 0.665)), over_twice=float(np.mean(g > 2.66))),
                 keep_rate_max_diff=float(np.abs(got - want).max() / sum(h[2] for h in hits[arm].values())), cars={})
        for lo, hi in DIST + [(0, 75)]:
            v = cars[(cars[:, 0] >= lo) & (cars[:, 0] < hi)]
            r['cars']['%d-%d' % (lo, hi)] = dict(
                n=len(v), beams_mean=float(v[:, 1].mean()), beams_p10=float(np.percentile(v[:, 1], 10)),
                beams_p90=float(np.percentile(v[:, 1], 90)), points_mean=float(v[:, 2].mean()),
                empty=float(np.mean(v[:, 2] == 0)), under5=float(np.mean(v[:, 2] < 5)))
        res[arm] = r
        print('\nB. %s: beams per draw %.2f %s, points per frame %.0f (SD %.0f), keep rate off by at most %.3f'
              % (arm, r['beams']['mean'], r['beams']['values'], r['points'], r['points_sd'], r['keep_rate_max_diff']))
        print('   gaps between neighbouring kept beams (deg): median %.2f, 10-90 %% %.2f to %.2f, max %.2f; under half a '
              'spacing %.3f, over two %.3f' % tuple(r['gap'][k] for k in ('median', 'p10', 'p90', 'max', 'under_half',
                                                                         'over_twice')))
    print('\nC. Car training boxes the full TOP cloud sees, per distance (m): beams on the car mean (10-90 %), points, '
          'share without a point')
    for k in res['lattice']['cars']:
        a, b = res['lattice']['cars'][k], res['random']['cars'][k]
        print('   %6s n %6d | lattice %5.2f (%d-%d) %7.1f %.3f | random %5.2f (%d-%d) %7.1f %.3f'
              % (k, a['n'], a['beams_mean'], a['beams_p10'], a['beams_p90'], a['points_mean'], a['empty'],
                 b['beams_mean'], b['beams_p10'], b['beams_p90'], b['points_mean'], b['empty']))
    json.dump(res, open(out, 'w'), indent=1)
    ratio = res['random']['points'] / res['lattice']['points']
    passed = same == min(40, len(idx)) and 0.97 <= ratio <= 1.03
    print('\npoints per frame, random / lattice %.3f -> %s' % (ratio, 'CHECKS PASSED' if passed else 'FAILED'))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
