"""Item 75b's ring scoring on Waymo val (experiments_md 20261003_05 §5 item 75b): item 50's ring view (analysis/
item50_waymo_rings.py: the Waymo dataset's own kitti evaluation path; Car GT outside a ring becomes Van, the evaluator's ignore
path; detections outside it are dropped; range = the box centre's LiDAR x-y distance) applied to any manifest of result.pkl
files, with Car BEV AND 3D AP_R40 per ring. The ring (0, inf) must reproduce each row's logged BEV within item 50's 0.02.
ANALYSIS: Waymo val labels score only.

    python3 analysis/item75_waymo_rings.py ap MANIFEST.json OUT.json [--cfg CFG] [--real-kernel] [--workers 4]

MANIFEST rows as analysis/item75_read.py writes them (row, seed, status, result, logged_bev, logged_3d); OUT has the layout
of analysis/item38_kitti_rings.py's (`rows`: pooled / rings with `bev` and `3d`, `reproduced`).
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))

CFG = 'cfgs/da-ieee-access/centerpoint-sourceonly-nuscenes2waymo.yaml'
TOL = 0.02
_W = {}


def _init(real_kernel, annos_path):
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    import _init_path  # noqa: F401
    import kitti_eval_cpu
    _W['official'] = kitti_eval_cpu.load_official_eval(real_kernel=real_kernel)
    _W['gt'] = pickle.load(open(annos_path, 'rb'))


def _score(r):
    import item50_waymo_rings as m50
    official, (frame_ids, gt_annos) = _W['official'], _W['gt']
    det_annos = pickle.load(open(r['result'], 'rb'))
    assert [d['frame_id'] for d in det_annos] == frame_ids, '%s: result.pkl frames do not align with the infos' % r['result']
    det, gt, dxy, gxy = m50.kitti_view(det_annos, gt_annos)
    out = []
    for lo, hi in [(0.0, float('inf'))] + m50.RINGS:
        dts, gts = zip(*[m50.ring_filter(d, g, a, b, lo, hi) for d, g, a, b in zip(det, gt, dxy, gxy)])
        n_gt = int(sum(official.clean_data(g, d, 0, 1)[0] for g, d in zip(gts, dts)))
        _, ap = official.get_official_eval_result(list(gts), list(dts), ['Car'])
        out.append(dict(lo=lo, hi=hi, n_gt=n_gt, bev=float(ap['Car_bev/moderate_R40']), **{'3d': float(ap['Car_3d/moderate_R40'])}))
    logged = r.get('logged_bev')
    diff = None if logged is None else out[0]['bev'] - logged
    print('%s s%d pooled %.4f logged %s' % (r['row'], r['seed'], out[0]['bev'], logged), flush=True)
    return dict(r, pooled=out[0], rings=out[1:], diff=diff, reproduced=bool(diff is not None and abs(diff) <= TOL))


def cmd_ap(args):
    import multiprocessing as mp
    from easydict import EasyDict
    import _init_path  # noqa: F401
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.utils import common_utils
    import item50_waymo_rings as m50
    os.chdir(TOOLS)
    cfg = cfg_from_yaml_file(args.cfg, EasyDict())
    block = cfg.DATA_CONFIG_TAR
    ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=cfg.CLASS_NAMES, root_path=None, training=False,
                                 logger=common_utils.create_logger(),
                                 model_ontology=cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None))
    annos_path = Path(args.out).with_suffix('.gt.pkl')
    pickle.dump(([info['frame_id'] for info in ds.infos], [info['annos'] for info in ds.infos]), open(annos_path, 'wb'))
    print('val frames %d (%s)' % (len(ds.infos), block.get('SAMPLED_INTERVAL', None)), flush=True)
    rows = [r for r in json.load(open(args.manifest)) if r['status'] == 'ok']
    with mp.get_context('spawn').Pool(args.workers, initializer=_init, initargs=(args.real_kernel, str(annos_path))) as pool:
        out = pool.map(_score, rows, chunksize=1)
    json.dump({'rings': m50.RINGS, 'kernel': 'cuda' if args.real_kernel else 'cpu', 'rows': out}, open(args.out, 'w'),
              indent=1, default=str)
    print('wrote', args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('ap')
    a.add_argument('manifest'); a.add_argument('out'); a.add_argument('--cfg', default=CFG)
    a.add_argument('--real-kernel', action='store_true'); a.add_argument('--workers', type=int, default=4)
    cmd_ap(p.parse_args())


if __name__ == '__main__':
    main()
