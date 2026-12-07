"""Item 110 (experiments_md 20261003_05 §5 item 110; the design is fixed in T05 before any by-range number is read): IA-SSD's
lattice term L - P and density term O - C1 by range band of the box centre, for item 98's x4 rows at seed 666 on Waymo, KITTI
and Lyft-40, with CenterPoint's seed-666 rows (item 42a's no-AdaBN scorings) scored by the same code beside. ANALYSIS: the
rows train on target labels and target val labels score them; nothing trains here and nothing feeds a method.

    python3 analysis/item110_iassd_rings.py manifest OUT.json            # stdlib only: result.pkl + logged value per scoring
    python3 analysis/item110_iassd_rings.py dry MANIFEST [--target T]    # what would be scored; no AP
    python3 analysis/item110_iassd_rings.py gate MANIFEST T OUT.json [--workers N] [--real-kernel]   # pooled (0, inf) only
    python3 analysis/item110_iassd_rings.py score MANIFEST T OUT.json [--workers N] [--real-kernel]  # pooled and bands
    python3 analysis/item110_iassd_rings.py read SCORE.json [--txt OUT.txt]                          # terms and words

Scoring: the code paths of the earlier by-range items, imported unchanged.
- KITTI: `kitti_eval_cpu.evaluate_rings` (items 38 / 48 / 49): the official evaluator, Car MODERATE BEV / 3D AP_R40 at IoU 0.7,
  GT from data/kitti/kitti_infos_val.pkl (the rows' DATA_CONFIG_TAR INFO_PATH), bands 0-10 / 10-20 / 20-30 / 30-40 / 40-70.4 m.
- Waymo: `item50_waymo_rings.kitti_view` + `ring_filter` (items 50 / 75b / 101), GT = the infos of the scoring config's
  DATA_CONFIG_TAR (Waymo val, every 5th frame), bands 0-10 / ... / 30-40 / 40-inf m, "all objects" regime.
- Lyft-40: the Lyft dataset's own kitti path (LyftDataset.kitti_eval: its map_name_to_kitti, transform_annotations_to_kitti_
  format with info_with_fakelidar False) with item 50's `ring_filter`; GT = the infos of the scoring config's DATA_CONFIG_TAR
  (Lyft val, LIDAR_CONFIG 40); bands as Waymo.
- A band is [lo, hi). Range = the box centre's x-y distance in the dataset's LiDAR frame, the convention of every earlier
  by-range item: result.pkl boxes are stored with SHIFT_COOR removed (DatasetTemplate / KittiDataset.generate_prediction_dicts)
  and GT boxes come unshifted from the infos; SHIFT_COOR is z-only on all three targets ([0, 0, 0] / [0, 0, 1.7] /
  [0, 0, 1.87]), so the x-y range is the same in either frame. Waymo's frame is the vehicle frame (the TOP lidar is 1.43 m
  ahead of its origin, data_processor.py); item 50's convention is kept so CenterPoint's earlier Waymo bands compare.
- A Car GT outside the band becomes Van (the evaluator's ignore path), a detection outside it is dropped.

Gate (fixed with the design; procedure only): every scoring's pooled Car BEV from this code must reproduce its logged value
within 0.02 (item 38's rule). A row with two scorings that misses it is still read if the mean of its two pooled values lies
inside the span of its two logged values widened by 0.05 at each end, and each scoring is within 0.10 of its own logged value
(flagged "fallback": the CPU IoU op flips pairs at IoU 0.7). Otherwise the row is not read, and a 1-GPU rescoring with the
CUDA kernel (--real-kernel, item 48's amendment) is proposed. A term with an unread row is not read.

Reading (`read`): per target and detector, each row's band value is the mean over its scorings; s(b) = L(b) - P(b) (lattice)
and O(b) - C1(b) (density); r(b) = s(b) / L(b) (resp. / O(b)). Near = mean over 0-10, 10-20, 20-30 m (below ~35 m, where SA
layer 1's 0.8-m ball spans more than one 1.33-deg nuScenes line); far = mean over 30-40 m and 40 m and beyond. Words (item 48's
form): "far" if far r >= 2 x max(near r, 0), mean far s >= 2 AP and no near band has s >= 3 AP; "near" the mirror; "none" if
every band has |s| < 3 AP and both means are under 2 AP in size; otherwise "whole range". H1 verdict (IA-SSD, lattice term):
"against H1" if any near band has s >= 3 AP; "supports H1" if the word is "far"; otherwise "no far term".
Tests: tests/test_item110_iassd_rings.py.
"""
import argparse
import ast
import copy
import json
import os
import pickle
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
LOGS = TOOLS / 'logs'
INF = float('inf')
TOL = 0.02          # item 38's rule, per scoring
SPAN_WIDEN = 0.05   # the fallback for a row with two scorings (item 109's tolerance)
FALLBACK_EACH = 0.10
BAND_PRESENT = 3.0  # AP: a band difference under this is not read at one seed
MEAN_FLOOR = 2.0    # AP: item 48's floor on the mean over the near or far bands
NEAR, FAR = (0, 1, 2), (3, 4)
BANDS = {'kitti': [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, 70.4)],   # item 38 / 48
         'waymo': [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, INF)],    # item 50
         'lyft40': [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, INF)]}
A = 'cfgs/da-ieee-access-analysis/item98/'
GT_CFG = {'waymo': A + 'iassd-x4-pb-evalonly-on-waymo.yaml', 'lyft40': A + 'iassd-x4-pb-evalonly-on-lyft40.yaml'}
LYFT_MAP = {'Car': 'Car', 'car': 'Car', 'pedestrian': 'Pedestrian', 'Pedestrian': 'Pedestrian', 'truck': 'Truck',
            'bicycle': 'Cyclist', 'motorcycle': 'Cyclist', 'Cyclist': 'Cyclist'}   # LyftDataset.kitti_eval's (pinned by a test)
INRUN = 'inrun'

# (target, detector, row, training job, scoring, job whose error log holds it, end of its "Result is save to" path)
ROWS = []
for _row, _job in (('O', 38380), ('P', 38482), ('L', 38486), ('C1', 38483)):        # item 98, Waymo val, epoch 7
    for _r in (1, 2):
        ROWS.append(('waymo', 'iassd', _row, _job, 'r%d' % _r, 38381 if _row == 'O' else _job,
                     '/i98_W_%s_x4_s666_%d_r%d' % (_row, _job, _r)))
for _row, _job in (('O', 38484), ('P', 38538), ('L', 38541), ('C1', 38544)):        # cropped KITTI val, epoch 152
    ROWS.append(('kitti', 'iassd', _row, _job, INRUN, _job, '/eval_with_train/epoch_152/val'))
    ROWS.append(('kitti', 'iassd', _row, _job, 'r2', _job, '/i98_K_%s_x4_s666_%d_r2' % (_row, _job)))
ROWS.append(('lyft40', 'iassd', 'O', 38489, INRUN, 38489, '/eval_with_train/epoch_30/val'))   # Lyft-40 val, epoch 30
ROWS.append(('lyft40', 'iassd', 'O', 38489, 'r2', 38489, '/i98_L40_O_x4_s666_38489_r2'))
for _row, _job in (('P', 38545), ('L', 38546), ('C1', 38547)):
    for _r in (1, 2):
        ROWS.append(('lyft40', 'iassd', _row, _job, 'r%d' % _r, _job, '/i98_L40_%s_x4_s666_%d_r%d' % (_row, _job, _r)))
ROWS += [   # CenterPoint, seed 666, the no-AdaBN scorings item 42a banked (episodes/20261108_05 §3.2)
    ('waymo', 'centerpoint', 'O', 31624, INRUN, 31624, '/eval_with_train/epoch_7/val'),
    ('waymo', 'centerpoint', 'P', 27807, 'item26', 31623, '/item26_P_27807'),
    ('waymo', 'centerpoint', 'L', 31823, 'item37a', 32266, '/item37a_LW_31823'),
    ('waymo', 'centerpoint', 'C1', 27850, 'item26', 31623, '/item26_C1_27850'),
    ('kitti', 'centerpoint', 'O', 26843, INRUN, 26843, '/eval_with_train/epoch_152/val'),
    ('kitti', 'centerpoint', 'P', 32283, INRUN, 32283, '/eval_with_train/epoch_152/val'),
    ('kitti', 'centerpoint', 'L', 32289, INRUN, 32289, '/eval_with_train/epoch_152/val'),
    ('kitti', 'centerpoint', 'C1', 31414, INRUN, 31414, '/eval_with_train/epoch_152/val'),   # C1_K = R3
    ('lyft40', 'centerpoint', 'O', 31978, INRUN, 31978, '/eval_with_train/epoch_30/val'),
    ('lyft40', 'centerpoint', 'P', 30312, 'fs34', 31985, '/fs34_P_30312'),
    ('lyft40', 'centerpoint', 'L', 32273, 'fs37', 32275, '/fs37_LL40_s666'),
    ('lyft40', 'centerpoint', 'C1', 30313, 'fs34', 31985, '/fs34_C1_30313'),
]

# Recorded pooled Car BEV per row (T05 item 109's table, unrounded, and /home/koyama/data/item98/item98_L40_C1.json for
# Lyft-40 C1; CenterPoint: item 42a's banked no-AdaBN values, two decimals). The manifest's logged values must match them.
RECORDED = {
    ('waymo', 'iassd', 'O'): (64.4877, 64.4109), ('waymo', 'iassd', 'P'): (49.8932, 49.8547),
    ('waymo', 'iassd', 'L'): (58.5735, 58.6000), ('waymo', 'iassd', 'C1'): (60.5046, 60.5074),
    ('kitti', 'iassd', 'O'): (79.4670, 79.6982), ('kitti', 'iassd', 'P'): (67.5749, 67.7759),
    ('kitti', 'iassd', 'L'): (69.1787, 69.6956), ('kitti', 'iassd', 'C1'): (73.8493, 74.0716),
    ('lyft40', 'iassd', 'O'): (78.3661, 78.3968), ('lyft40', 'iassd', 'P'): (67.2017, 67.1464),
    ('lyft40', 'iassd', 'L'): (68.9053, 68.8812), ('lyft40', 'iassd', 'C1'): (68.3679, 68.5770),
    ('waymo', 'centerpoint', 'O'): (65.63,), ('waymo', 'centerpoint', 'P'): (19.60,),
    ('waymo', 'centerpoint', 'L'): (55.40,), ('waymo', 'centerpoint', 'C1'): (57.78,),
    ('kitti', 'centerpoint', 'O'): (80.33,), ('kitti', 'centerpoint', 'P'): (19.77,),
    ('kitti', 'centerpoint', 'L'): (68.09,), ('kitti', 'centerpoint', 'C1'): (58.21,),
    ('lyft40', 'centerpoint', 'O'): (76.60,), ('lyft40', 'centerpoint', 'P'): (44.81,),
    ('lyft40', 'centerpoint', 'L'): (65.49,), ('lyft40', 'centerpoint', 'C1'): (64.02,),
}
# Identity checks against earlier by-range outputs of the same code (CenterPoint rows only).
IDENTITY = {('kitti', 'O'): ('/home/koyama/data/item47/item48_ap_fwd.json', 'O', 0.01),
            ('kitti', 'P'): ('/home/koyama/data/item47/item48_ap_fwd.json', 'P', 0.01),
            ('kitti', 'L'): ('/home/koyama/data/item47/item48_ap_fwd.json', 'L', 0.01),
            ('kitti', 'C1'): ('/home/koyama/data/item47/item48_ap_fwd.json', 'C1', 0.01),
            ('waymo', 'O'): ('/home/koyama/data/item75b/ap.json', 'O', 0.05)}   # 75b used the CUDA kernel


# ---------------------------------------------------------------- manifest (stdlib only)
HDR = 'Car AP_R40@0.70, 0.70, 0.70:'
SAVE = 'Result is save to '


def log_lines(job):
    files = sorted(LOGS.glob('error_%d_*.txt' % job))
    if len(files) != 1:
        return None
    return files[0].read_bytes().decode('utf-8', 'replace').replace('\r', '\n').split('\n')


def find_scoring(lines, suffix):
    """(result dir, logged moderate Car BEV, 3D) of the one scoring whose saved path ends with `suffix`; the AP block is the
    last Car IoU-0.7 block between the previous save line and this one. Raises if the match is not unique."""
    saves = [i for i, ln in enumerate(lines) if SAVE in ln]
    hits = [i for i in saves if lines[i].split(SAVE, 1)[1].strip().rstrip('/').endswith(suffix)]
    if len(hits) != 1:
        raise LookupError('%d save lines end with %s' % (len(hits), suffix))
    i = hits[0]
    prev = max([j for j in saves if j < i], default=-1)
    blocks = [k for k in range(prev + 1, i) if lines[k].strip().endswith(HDR)]
    if not blocks:
        raise LookupError('no Car AP block before %s' % suffix)
    k = blocks[-1]
    assert lines[k + 2].lstrip().startswith('bev') and lines[k + 3].lstrip().startswith('3d'), lines[k:k + 4]
    bev = float(lines[k + 2].split(':')[-1].split(',')[1])     # moderate column (= every column on Waymo / Lyft)
    d3 = float(lines[k + 3].split(':')[-1].split(',')[1])
    res = lines[i].split(SAVE, 1)[1].strip().replace('/storage/', '/home/koyama/data/')
    return res, bev, d3


def build_manifest():
    out = []
    for target, det, row, job, scoring, log_job, suffix in ROWS:
        r = dict(target=target, det=det, row=row, job=job, scoring=scoring, log_job=log_job, suffix=suffix)
        lines = log_lines(log_job)
        if lines is None:
            out.append(dict(r, status='no unique log for job %d' % log_job))
            continue
        try:
            res, bev, d3 = find_scoring(lines, suffix)
        except LookupError as e:
            out.append(dict(r, status=str(e)))
            continue
        pkl = Path(res) / 'result.pkl'
        out.append(dict(r, status='ok' if pkl.exists() else 'result.pkl missing', result=str(pkl), logged_bev=bev,
                        logged_3d=d3))
    return out


def check_recorded(manifest):
    """Problems: a row whose logged values do not match RECORDED (IA-SSD: the same pair to 1e-4; CenterPoint: 0.005)."""
    probs = []
    for key, rec in RECORDED.items():
        got = sorted(m['logged_bev'] for m in manifest if (m['target'], m['det'], m['row']) == key and 'logged_bev' in m)
        tol = 1e-4 if key[1] == 'iassd' else 0.005
        if len(got) != len(rec) or any(abs(a - b) > tol for a, b in zip(got, sorted(rec))):
            probs.append('%s %s %s: logged %s, recorded %s' % (key + (got, rec)))
    return probs


def cmd_manifest(args):
    m = build_manifest()
    json.dump(m, open(args.out, 'w'), indent=1)
    for r in m:
        print('%-6s %-11s %-2s %d %-7s %-24s %s' % (r['target'], r['det'], r['row'], r['job'], r['scoring'], r['status'],
                                                    r.get('logged_bev')))
    probs = check_recorded(m)
    print('recorded values: %s' % ('all match' if not probs else 'MISMATCH\n  ' + '\n  '.join(probs)))
    return 1 if probs or any(r['status'] != 'ok' for r in m) else 0


def cmd_dry(args):
    m = json.load(open(args.manifest))
    for t in [args.target] if args.target else ('waymo', 'kitti', 'lyft40'):
        print('== %s: bands %s; GT %s' % (t, ' / '.join('%g-%g' % b for b in BANDS[t]),
                                          GT_CFG.get(t, 'data/kitti/kitti_infos_val.pkl')))
        for r in m:
            if r['target'] == t:
                print('  %-11s %-2s %d %-7s logged %s  %s  %s' % (r['det'], r['row'], r['job'], r['scoring'], r.get('logged_bev'),
                                                                r['status'], r.get('result')))
    return 0


# ---------------------------------------------------------------- views and scoring (container)
def box_key(anno):
    """The key transform_annotations_to_kitti_format takes boxes from, in its order."""
    for k in ('boxes_lidar', 'gt_boxes_lidar', 'gt_boxes'):
        if k in anno:
            return k
    raise KeyError('no box array in the annotation')


def lyft_view(det_annos, gt_infos):
    """LyftDataset.kitti_eval's conversion, with every box's LiDAR x-y kept for the bands."""
    import numpy as np
    from pcdet.datasets.kitti import kitti_utils
    det, gt = copy.deepcopy(det_annos), copy.deepcopy(gt_infos)
    dxy = [np.asarray(d[box_key(d)])[:, :2] if len(d['name']) else np.zeros((0, 2)) for d in det]
    gxy = [np.asarray(g[box_key(g)])[:, :2] if len(g['gt_names']) else np.zeros((0, 2)) for g in gt]
    kitti_utils.transform_annotations_to_kitti_format(det, map_name_to_kitti=LYFT_MAP)
    kitti_utils.transform_annotations_to_kitti_format(gt, map_name_to_kitti=LYFT_MAP, info_with_fakelidar=False)
    return det, gt, dxy, gxy


def lyft_frame_id(info):
    return Path(info['lidar_path']).stem      # LyftDataset.__getitem__'s frame_id


def build_gt(target, out_path):
    """Pickle (frame ids, GT annos) of the scoring config's DATA_CONFIG_TAR, as items 50 / 75 do."""
    from easydict import EasyDict
    import _init_path  # noqa: F401
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.utils import common_utils
    os.chdir(TOOLS)
    cfg = cfg_from_yaml_file(GT_CFG[target], EasyDict())
    block = cfg.DATA_CONFIG_TAR
    ds = DATASETS[block.DATASET](dataset_cfg=block, class_names=cfg.CLASS_NAMES, root_path=None, training=False,
                                 logger=common_utils.create_logger(),
                                 model_ontology=cfg.get('EVAL_ONTOLOGY', None) or cfg.get('ONTOLOGY', None))
    if target == 'waymo':
        ids, annos = [i['frame_id'] for i in ds.infos], [i['annos'] for i in ds.infos]
    else:
        ids, annos = [lyft_frame_id(i) for i in ds.infos], list(ds.infos)
    pickle.dump((ids, annos), open(out_path, 'wb'))
    print('%s val frames %d' % (target, len(ids)), flush=True)
    return len(ids)


_W = {}


def _init(target, real_kernel, gt_path):
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    import _init_path  # noqa: F401
    import kitti_eval_cpu
    _W['official'] = kitti_eval_cpu.load_official_eval(real_kernel=real_kernel)
    _W['target'] = target
    _W['gt'] = pickle.load(open(gt_path, 'rb')) if gt_path else None


def score_one(task):
    """Pooled first, then the bands asked for: [{'lo', 'hi', 'n_gt', 'bev', '3d'}]."""
    official, target = _W['official'], _W['target']
    bands = [(0.0, INF)] + [tuple(b) for b in task['bands']]
    if target == 'kitti':
        import kitti_eval_cpu
        out = [dict(lo=g['lo'], hi=g['hi'], n_gt=g['n_gt'], bev=g['bev'], **{'3d': g['3d']})
               for g in kitti_eval_cpu.evaluate_rings(task['result'], bands, official=official)]
    else:
        import item50_waymo_rings as m50
        frame_ids, gt_annos = _W['gt']
        det_annos = pickle.load(open(task['result'], 'rb'))
        assert [d['frame_id'] for d in det_annos] == frame_ids, '%s: frames do not align with the infos' % task['result']
        view = m50.kitti_view if target == 'waymo' else lyft_view
        det, gt, dxy, gxy = view(det_annos, gt_annos)
        out = []
        for lo, hi in bands:
            dts, gts = zip(*[m50.ring_filter(d, g, a, b, lo, hi) for d, g, a, b in zip(det, gt, dxy, gxy)])
            n_gt = int(sum(official.clean_data(g, d, 0, 1)[0] for g, d in zip(gts, dts)))
            if n_gt == 0:
                out.append(dict(lo=lo, hi=hi, n_gt=0, bev=None, **{'3d': None}))
                continue
            _, ap = official.get_official_eval_result(list(gts), list(dts), ['Car'])
            out.append(dict(lo=lo, hi=hi, n_gt=n_gt, bev=float(ap['Car_bev/moderate_R40']),
                            **{'3d': float(ap['Car_3d/moderate_R40'])}))
    diff = out[0]['bev'] - task['logged_bev']
    print('%s %s %s %d %s pooled %.4f logged %.4f diff %+.4f' % (task['target'], task['det'], task['row'], task['job'],
                                                                task['scoring'], out[0]['bev'], task['logged_bev'], diff),
          flush=True)
    return dict(task, pooled=out[0], bands_ap=out[1:], diff=diff, reproduced=bool(abs(diff) <= TOL))


def gate_row(pairs):
    """pairs = [(pooled from this code, logged)] of one row -> 'pass', 'pass (fallback)' or 'fail' (module docstring)."""
    if all(abs(t - l) <= TOL for t, l in pairs):
        return 'pass'
    if len(pairs) == 2:
        mean_t = sum(t for t, _ in pairs) / 2
        lo, hi = min(l for _, l in pairs) - SPAN_WIDEN, max(l for _, l in pairs) + SPAN_WIDEN
        if lo <= mean_t <= hi and all(abs(t - l) <= FALLBACK_EACH for t, l in pairs):
            return 'pass (fallback)'
    return 'fail'


def gate_table(scored):
    rows = {}
    for s in scored:
        rows.setdefault((s['det'], s['row']), []).append(s)
    out = {}
    for k, ss in rows.items():
        out['%s %s' % k] = dict(verdict=gate_row([(s['pooled']['bev'], s['logged_bev']) for s in ss]),
                                scorings=[dict(scoring=s['scoring'], pooled=s['pooled']['bev'], logged=s['logged_bev'],
                                               diff=s['diff']) for s in ss])
    return out


def run(args, bands):
    import multiprocessing as mp
    m = [r for r in json.load(open(args.manifest)) if r['target'] == args.target]
    missing = [r for r in m if r['status'] != 'ok']
    for r in missing:
        print('not scored: %s %s %s %s (%s)' % (r['det'], r['row'], r['job'], r['scoring'], r['status']), flush=True)
    tasks = [dict(r, bands=bands) for r in m if r['status'] == 'ok']
    gt_path = None
    if args.target != 'kitti':
        gt_path = str(Path(args.out).with_suffix('.gt.pkl'))
        build_gt(args.target, gt_path)
    with mp.get_context('spawn').Pool(args.workers, initializer=_init,
                                      initargs=(args.target, args.real_kernel, gt_path)) as pool:
        scored = pool.map(score_one, tasks, chunksize=1)
    return scored, missing


def cmd_gate(args):
    scored, missing = run(args, [])
    table = gate_table(scored)
    json.dump(dict(target=args.target, kernel='cuda' if args.real_kernel else 'cpu', gate=table,
                   not_scored=[dict(det=r['det'], row=r['row'], scoring=r['scoring'], status=r['status']) for r in missing]),
              open(args.out, 'w'), indent=1)
    print('\nGATE (pooled Car BEV, this code vs logged; per scoring 0.02, fallback span +- 0.05):')
    for k, v in sorted(table.items()):
        print('  %-16s %-16s %s' % (k, v['verdict'], '; '.join('%s %.4f vs %.4f (%+.4f)' % (
            s['scoring'], s['pooled'], s['logged'], s['diff']) for s in v['scorings'])))
    return 0 if all(v['verdict'] != 'fail' for v in table.values()) and not missing else 1


def cmd_score(args):
    scored, missing = run(args, BANDS[args.target])
    json.dump(dict(target=args.target, kernel='cuda' if args.real_kernel else 'cpu', bands=BANDS[args.target],
                   rows=scored, gate=gate_table(scored),
                   not_scored=[dict(det=r['det'], row=r['row'], scoring=r['scoring'], status=r['status']) for r in missing]),
              open(args.out, 'w'), indent=1, default=str)
    print('wrote', args.out)
    return 0


# ---------------------------------------------------------------- reading
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def term(a, b):
    """s(b) = a(b) - b(b) and r(b) = s(b) / a(b) per band (a = the row on the less perturbed data: L, resp. O)."""
    s = [x - y for x, y in zip(a, b)]
    r = [d / x if x else 0.0 for d, x in zip(s, a)]
    return s, r


def classify(s, r):
    near_r, far_r = mean(r[i] for i in NEAR), mean(r[i] for i in FAR)
    near_s, far_s = mean(s[i] for i in NEAR), mean(s[i] for i in FAR)
    if far_r >= 2 * max(near_r, 0) and far_s >= MEAN_FLOOR and all(s[i] < BAND_PRESENT for i in NEAR):
        return 'far'
    if near_r >= 2 * max(far_r, 0) and near_s >= MEAN_FLOOR and all(s[i] < BAND_PRESENT for i in FAR):
        return 'near'
    if all(abs(x) < BAND_PRESENT for x in s) and abs(near_s) < MEAN_FLOOR and abs(far_s) < MEAN_FLOOR:
        return 'none'
    return 'whole range'


def h1_verdict(s, r):
    if any(s[i] >= BAND_PRESENT for i in NEAR):
        note = ''
        if abs(s[0]) < BAND_PRESENT and (s[1] >= BAND_PRESENT or s[2] >= BAND_PRESENT):
            note = ' (from 10 m on, as SA layer 1\'s 0.2-m scale would give)'
        return 'against H1' + note
    return 'supports H1' if classify(s, r) == 'far' else 'no far term'


def row_values(rows, det, row, gate):
    """(pooled, [band BEV], [band 3D], scoring spread per band) of a row read by the gate, else None."""
    ss = [x for x in rows if x['det'] == det and x['row'] == row]
    g = gate.get('%s %s' % (det, row))
    if not ss or g is None or g['verdict'] == 'fail' or any(b['bev'] is None for x in ss for b in x['bands_ap']):
        return None
    nb = len(ss[0]['bands_ap'])
    bev = [mean(x['bands_ap'][i]['bev'] for x in ss) for i in range(nb)]
    d3 = [mean(x['bands_ap'][i]['3d'] for x in ss) for i in range(nb)]
    spread = [max(x['bands_ap'][i]['bev'] for x in ss) - min(x['bands_ap'][i]['bev'] for x in ss) for i in range(nb)]
    return dict(pooled=mean(x['pooled']['bev'] for x in ss), bev=bev, d3=d3, spread=spread, n=len(ss),
                n_gt=[ss[0]['bands_ap'][i]['n_gt'] for i in range(nb)], gate=g['verdict'])


def identity_checks(d):
    out = []
    for (target, row), (path, ref_row, tol) in IDENTITY.items():
        if target != d['target']:
            continue
        mine = [x for x in d['rows'] if x['det'] == 'centerpoint' and x['row'] == row]
        if not mine or not Path(path).exists():
            out.append('%s %s: not checked' % (target, row))
            continue
        ref = json.load(open(path))
        cand = [x for x in ref['rows'] if x.get('row') == ref_row and x.get('stats', 'none') == 'none'
                and Path(x['result']) == Path(mine[0]['result'])]   # matched by result.pkl (75b labels 31624 "667")
        if len(cand) != 1:
            out.append('%s %s: reference row not found' % (target, row))
            continue
        dev = max(abs(a['bev'] - b['bev']) for a, b in zip(mine[0]['bands_ap'], cand[0]['rings']))
        out.append('%s CenterPoint %s per band vs %s: max |diff| %.4f -> %s' % (target, row, Path(path).name, dev,
                                                                              'pass' if dev <= tol else 'FAIL'))
    return out


def cmd_read(args):
    d = json.load(open(args.path))
    bands, gate, rows = d['bands'], d['gate'], d['rows']
    names = ['%g-%g' % (lo, hi) if hi != INF else '%g+' % lo for lo, hi in bands]
    L = ['item 110, %s: Car BEV AP_R40 at IoU 0.7 by band of the box centre (%s; kernel %s), seed 666, ANALYSIS' % (
        d['target'], ' / '.join(names), d['kernel'])]
    L += ['identity: ' + x for x in identity_checks(d)]
    L.append('gate: ' + '; '.join('%s %s' % (k, v['verdict']) for k, v in sorted(gate.items())))
    res = {'target': d['target'], 'bands': names, 'rows': {}, 'terms': {}}
    for det in ('iassd', 'centerpoint'):
        vals = {row: row_values(rows, det, row, gate) for row in ('O', 'P', 'L', 'C1')}
        res['rows'][det] = vals
        L.append('\n%s' % ('IA-SSD x4 (item 98)' if det == 'iassd' else 'CenterPoint (item 42a rows), beside'))
        for row, v in vals.items():
            L.append('  %-2s %s' % (row, 'not read' if v is None else '%s | pooled %.2f | 3D %s | scoring spread %s | n_gt %s | %s' % (
                ' '.join('%6.2f' % x for x in v['bev']), v['pooled'], ' '.join('%.2f' % x for x in v['d3']),
                ' '.join('%.2f' % x for x in v['spread']) if v['n'] > 1 else '-', '/'.join(map(str, v['n_gt'])), v['gate'])))
        for name, (a, b) in (('lattice L - P', ('L', 'P')), ('density O - C1', ('O', 'C1'))):
            if vals[a] is None or vals[b] is None:
                L.append('  %s: not read (a row is not read)' % name)
                continue
            s, r = term(vals[a]['bev'], vals[b]['bev'])
            word = classify(s, r)
            entry = dict(s=s, r=r, pooled=vals[a]['pooled'] - vals[b]['pooled'], word=word,
                         near_s=mean(s[i] for i in NEAR), far_s=mean(s[i] for i in FAR),
                         near_r=mean(r[i] for i in NEAR), far_r=mean(r[i] for i in FAR))
            if name.startswith('lattice') and det == 'iassd':      # H1 is about IA-SSD's ball query only
                entry['h1'] = h1_verdict(s, r)
            res['terms']['%s %s' % (det, name)] = entry
            L.append('  %-15s %s | pooled %+.2f | near / far s %+.2f / %+.2f, r %.3f / %.3f -> %s%s' % (
                name, ' '.join('%+6.2f' % x for x in s), entry['pooled'], entry['near_s'], entry['far_s'], entry['near_r'],
                entry['far_r'], word, ('; ' + entry['h1']) if 'h1' in entry else ''))
    a, b = res['terms'].get('iassd lattice L - P'), res['terms'].get('centerpoint lattice L - P')
    if a and b and a['word'] == 'far' and b['word'] == 'far':
        L.append('both detectors read "far": the bands do not separate H1 from a range effect common to both')
    text = '\n'.join(L) + '\n'
    print(text, end='')
    if args.txt:
        Path(args.txt).write_text(text)
        Path(args.txt).with_suffix('.json').write_text(json.dumps(res, indent=1, default=str))
    return 0


def lyft_map_in_dataset_source():
    """The map_name_to_kitti dict literal of LyftDataset.kitti_eval, read from the source (for the test)."""
    src = (TOOLS.parent / 'pcdet/datasets/lyft/lyft_dataset.py').read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'kitti_eval':
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and any(getattr(t, 'id', None) == 'map_name_to_kitti' for t in sub.targets):
                    return ast.literal_eval(sub.value)
    raise LookupError('map_name_to_kitti not found in LyftDataset.kitti_eval')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('manifest'); s.add_argument('out')
    s = sub.add_parser('dry'); s.add_argument('manifest'); s.add_argument('--target', choices=list(BANDS))
    for name in ('gate', 'score'):
        s = sub.add_parser(name); s.add_argument('manifest'); s.add_argument('target', choices=list(BANDS))
        s.add_argument('out'); s.add_argument('--workers', type=int, default=4); s.add_argument('--real-kernel', action='store_true')
    s = sub.add_parser('read'); s.add_argument('path'); s.add_argument('--txt', default=None)
    args = p.parse_args()
    return {'manifest': cmd_manifest, 'dry': cmd_dry, 'gate': cmd_gate, 'score': cmd_score, 'read': cmd_read}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
