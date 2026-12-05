"""Item 101 (experiments_md 20261003_05 §5 item 101; the manuscript session's request of 2026-12-05): the A4 chain's
pseudo-labelling gain by range, PL - T per ring, scored exactly as item 50 scored nuScenes->Waymo (analysis/item50_waymo_rings.py:
the Waymo dataset's own kitti evaluation path, Car GT outside the ring becomes Van, detections outside it are dropped, range =
the box centre's x-y distance; rings 0-10 / 10-20 / 20-30 / 30-40 / 40-inf m; Car BEV AP_R40 IoU 0.7, all objects).
ANALYSIS: Waymo labels score only. CPU job.

    python3 analysis/item101_a4_rings.py OUT.json [--workers 3]

Rows (saved predictions, no inference):
  T   29375: the A4 teacher 29354 epoch 20 at the rule-G SHIFT_COOR (-0.044), the stage-3 row's input (T of the reading)
  PL  29511: the A4 row, epoch 20, in-run evaluation (W&B emkcgj5y)
  T0  29354: the teacher's in-run evaluation at z = 0 (W&B dladrdz3), beside
Gate: each row's ring (0, inf) reproduces its logged pooled value within 0.02 (item 50's tolerance), else it is not read.
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis'))
sys.path.insert(0, str(TOOLS))
import item50_waymo_rings as I  # noqa: E402

CFG = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml'
OUT = TOOLS.parent / 'output' / 'da-ieee-access'
W = '/home/koyama/data/wandb'
ROWS = [
    dict(row='T', job=29375, logged=49.2636,
         pkl=str(OUT / 'centerpoint-accum-procdepth-nuscenes2waymo/20261017_a4_stage2/eval/epoch_20/val/a4_teacher_ruleG_m0044/result.pkl')),
    dict(row='PL', job=29511, logged=53.8971,
         pkl=W + '/run-20261018_143343-emkcgj5y/files/eval/eval_with_train/epoch_20/val/result.pkl'),
    dict(row='T0', job=29354, logged=49.2805,
         pkl=W + '/run-20261017_221151-dladrdz3/files/eval/eval_with_train/epoch_20/val/result.pkl'),
]


def score(r):
    official, (frame_ids, gt_annos) = I._W['official'], I._W['gt']
    det_annos = pickle.load(open(r['pkl'], 'rb'))
    assert [d['frame_id'] for d in det_annos] == frame_ids, '%s: result.pkl frames do not align with the infos' % r['pkl']
    det, gt, dxy, gxy = I.kitti_view(det_annos, gt_annos)
    out = []
    for lo, hi in [(0.0, float('inf'))] + I.RINGS:
        dts, gts = zip(*[I.ring_filter(d, g, a, b, lo, hi) for d, g, a, b in zip(det, gt, dxy, gxy)])
        n_gt = int(sum(official.clean_data(g, d, 0, 1)[0] for g, d in zip(gts, dts)))
        _, ap = official.get_official_eval_result(list(gts), list(dts), ['Car'])
        out.append(dict(lo=lo, hi=hi, n_gt=n_gt, bev=float(ap['Car_bev/moderate_R40'])))
    diff = out[0]['bev'] - r['logged']
    print('%s (job %d) pooled %.4f logged %.4f diff %+.4f' % (r['row'], r['job'], out[0]['bev'], r['logged'], diff), flush=True)
    return dict(r, pooled=out[0], rings=out[1:], diff=diff, reproduced=bool(abs(diff) <= I.TOL))


def main():
    import multiprocessing as mp
    from easydict import EasyDict
    import _init_path  # noqa: F401
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.utils import common_utils
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    os.chdir(TOOLS)
    cfg = cfg_from_yaml_file(CFG, EasyDict())
    block = cfg.DATA_CONFIG_TAR
    ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=cfg.CLASS_NAMES, root_path=None, training=False,
                                 logger=common_utils.create_logger(),
                                 model_ontology=cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None))
    annos_path = Path(args.out).with_suffix('.gt.pkl')
    pickle.dump(([info['frame_id'] for info in ds.infos], [info['annos'] for info in ds.infos]), open(annos_path, 'wb'))
    print('val frames %d' % len(ds.infos), flush=True)
    with mp.get_context('spawn').Pool(args.workers, initializer=I._init, initargs=(False, str(annos_path))) as pool:
        res = pool.map(score, ROWS, chunksize=1)
    json.dump({'rings': I.RINGS, 'rows': res}, open(args.out, 'w'), indent=1, default=str)
    by = {r['row']: r for r in res}
    print('\nCar BEV AP_R40 IoU 0.7 by ring (n GT; T at rule G, PL, PL - T; T0 at z = 0 beside)')
    for k, (lo, hi) in enumerate([(0.0, float('inf'))] + I.RINGS):
        get = (lambda r: r['pooled']) if k == 0 else (lambda r, k=k: r['rings'][k - 1])
        t, pl, t0 = get(by['T']), get(by['PL']), get(by['T0'])
        print('  %5.0f-%-5s n %6d  T %6.2f  PL %6.2f  PL - T %+6.2f   T0 %6.2f' % (
            lo, 'inf' if hi == float('inf') else '%.0f' % hi, pl['n_gt'], t['bev'], pl['bev'], pl['bev'] - t['bev'], t0['bev']))
    bad = [r['row'] for r in res if not r['reproduced']]
    print('gate: %s' % ('PASS' if not bad else 'FAIL ' + ', '.join(bad)))
    print('wrote', args.out)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
