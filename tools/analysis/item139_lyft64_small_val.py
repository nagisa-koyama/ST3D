"""Item 139 (experiments_md 20261003_05 §5): whether Lyft-64's val set is too small. ANALYSIS only.

Three analyses of SAVED predictions and of the labels; nothing is trained or rescored on a GPU.
  1. O_L40's Car BEV AP over every 5-scene subset of Lyft-40 val (C(25, 5) = 53,130), per seed.
  2. Per scene on Lyft-64 val: O_L64, L_40->L_64 as trained and under AdaBN (item 135), per seed.
  3. Ground-truth statistics of Lyft-64 / Lyft-40 TRAIN and val (cars per frame, range, points per box),
     and Lyft-64 val's pooled value against every 5-scene subset of Lyft-64 TRAIN and Lyft-40 val.

The evaluator is the official KITTI one with the CPU IoU kernel (kitti_eval_cpu.load_official_eval), Car BEV
AP_R40 at IoU 0.7, moderate. Ground truth and detections are put into KITTI format by LyftDataset.kitti_eval itself
(its final call is intercepted), on the infos filtered by LyftDataset.filter_by_lidar_config, as evaluation() does.

Subsets. Per-frame IoU, ignore flags and matched scores are computed once with the evaluator's own functions. A frame's
(tp, fp, fn) at a score threshold change only at the frame's own detection scores, so they are stored at those scores
and summed per scene. A subset's AP then follows eval_class exactly: thresholds from the subset's matched scores
(get_thresholds), statistics summed over its frames, precision made monotone, get_mAP_R40. Check 2 compares this with
the official evaluator run on the same frames.

    python item139_lyft64_small_val.py --out /home/koyama/data/item139 [--workers 8]
"""
import argparse
import copy
import itertools
import json
import logging
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402  (the live repo's pcdet)
import kitti_eval_cpu  # noqa: E402

ST3D = TOOLS.parent
LYFT = ST3D / 'data/lyft'
ROOT = LYFT / 'trainval'                     # DATA_PATH / VERSION, as LyftDataset's root_path
WANDB = Path('/home/koyama/data/wandb')
I135 = ST3D / 'output/da-ieee-access-analysis/item135/centerpoint-item135-ol40-on-lyft64-ruleg'
O_L40_CFG = TOOLS / 'cfgs/da-ieee-access-analysis/factorswap-lyft40/centerpoint-factorswap-lyft40-oracle.yaml'

KEY = 'Car_bev/moderate_R40'
MIN_OVERLAP = 0.7                            # get_official_eval_result's Car BEV entry
CLASS, DIFFICULTY, METRIC = 0, 1, 1          # Car, moderate, BEV

O_L64_LOGGED = (62.3439, 62.5442)            # the values analysis 1 places (item 139's declaration)


def _i135(tag):
    return I135 / tag / 'eval/epoch_30' / tag / 'result.pkl'


ROWS = [
    # key, train job, W&B (eval row for item 135's), platform, predictions, logged Car BEV
    ('OL40_s666', 31978, '1r0c9h3f', '40',
     WANDB / 'run-20261106_145000-1r0c9h3f/files/eval/eval_with_train/epoch_30/val/result.pkl', 76.6002),
    ('OL40_s667', 32128, 'jrz4p4d9', '40',
     WANDB / 'run-20261107_131329-jrz4p4d9/files/eval/eval_with_train/epoch_30/val/result.pkl', 76.6579),
    ('OL64_s666', 31976, 'rqey6sjv', '64',
     WANDB / 'run-20261106_133934-rqey6sjv/files/eval/eval_with_train/epoch_30/val/result.pkl', 62.3439),
    ('OL64_s667', 32126, 'szervtiv', '64',
     WANDB / 'run-20261107_131331-szervtiv/files/eval/eval_with_train/epoch_30/val/result.pkl', 62.5442),
    ('L40L64_none_s666', 31978, 'vuk2gxrd', '64', _i135('i135_ol40-on-lyft64-ruleg_none_s666_31978'), 54.4619),
    ('L40L64_none_s667', 32128, 'y2qqgoah', '64', _i135('i135_ol40-on-lyft64-ruleg_none_s667_32128'), 54.8655),
    ('L40L64_adabn_s666', 31978, 'l4k0m7wp', '64', _i135('i135_ol40-on-lyft64-ruleg_target_s666_31978'), 66.6991),
    ('L40L64_adabn_s667', 32128, 'j0c11ixp', '64', _i135('i135_ol40-on-lyft64-ruleg_target_s667_32128'), 66.8177),
]

# Analysis 3: range bins in the LiDAR x-y plane. 13 bins over 5-70 m plus below 5 m and from 70 m.
EDGES = np.array([0.0] + [5.0 * k for k in range(1, 15)] + [np.inf])
BIN_LABELS = ['<5'] + ['%d-%d' % (5 * k, 5 * k + 5) for k in range(1, 14)] + ['>=70']
FAR = list(range(8, 14))                     # 40-70 m
IN_5_70 = list(range(1, 14))                 # 5-70 m
MID = list(range(4, 8))                      # 20-40 m


# ----------------------------------------------------------------------------------------------- evaluator pieces

def lyft_stub(lidar_config):
    """A LyftDataset without __init__: enough for filter_by_lidar_config and kitti_eval."""
    from easydict import EasyDict
    from pcdet.datasets.lyft.lyft_dataset import LyftDataset
    ds = LyftDataset.__new__(LyftDataset)
    ds.dataset_cfg = EasyDict({'LIDAR_CONFIG': lidar_config})
    ds.logger = logging.getLogger('item139')
    ds.draw_conf_calib_curve = False
    ds.run_conf_calib = False
    return ds


def kitti_format(ds, det_annos, infos):
    """(gt, dt) exactly as LyftDataset.kitti_eval hands them to get_official_eval_result (Car only)."""
    import pcdet.datasets.kitti.kitti_object_eval_python.eval as canon
    got = {}
    real = canon.get_official_eval_result

    def capture(gt_annos, dt_annos, current_classes, PR_detail_dict=None):
        got.update(gt=gt_annos, dt=dt_annos, classes=list(current_classes))
        return '', {}

    canon.get_official_eval_result = capture
    try:
        ds.kitti_eval(copy.deepcopy(det_annos), copy.deepcopy(infos), ['Car'])
    finally:
        canon.get_official_eval_result = real
    assert got['classes'] == ['Car'], got['classes']
    return got['gt'], got['dt']


def frame_tables(off, gt, dt):
    """Per frame: (scores ascending, (tp, fp, fn) at each score and at +inf, matched scores, valid GT count)."""
    overlaps, _, _, _ = off.calculate_iou_partly(dt, gt, METRIC, 100)   # eval_class's argument order
    gds, dds, igs, ids, dcs, _, _ = off._prepare_data(gt, dt, CLASS, DIFFICULTY)
    out = []
    for i in range(len(gt)):
        args = (overlaps[i], gds[i], dds[i], igs[i], ids[i], dcs[i], METRIC)
        tps = off.compute_statistics_jit(*args, min_overlap=MIN_OVERLAP, thresh=0.0, compute_fp=False)[4]
        scores = np.unique(dds[i][:, -1])
        stats = np.zeros((len(scores) + 1, 3), np.int64)
        for k, t in enumerate(list(scores) + [np.inf]):
            tp, fp, fn = off.compute_statistics_jit(*args, min_overlap=MIN_OVERLAP, thresh=float(t),
                                                    compute_fp=True)[:3]
            stats[k] = (tp, fp, fn)
        out.append((scores, stats, np.asarray(tps, np.float64), int((np.asarray(igs[i]) == 0).sum())))
    return out


def scene_table(frames):
    """Sum frames' step functions on the union of their scores; the last row is the threshold above every score."""
    union = np.unique(np.concatenate([f[0] for f in frames])) if frames else np.zeros(0)
    tab = np.zeros((len(union) + 1, 3), np.int64)
    for scores, stats, _, _ in frames:
        tab[:-1] += stats[np.searchsorted(scores, union, 'left')]
        tab[-1] += stats[-1]
    tps = np.concatenate([f[2] for f in frames]) if frames else np.zeros(0)
    return union, tab, tps, int(sum(f[3] for f in frames))


def subset_ap(off, scenes):
    """eval_class's Car BEV moderate AP_R40 over the union of the given scene tables."""
    tps = np.concatenate([s[2] for s in scenes])
    nvalid = sum(s[3] for s in scenes)
    if nvalid == 0:
        return None
    thr = np.array(off.get_thresholds(tps.copy(), nvalid), np.float64)
    pr = np.zeros((len(thr), 3), np.int64)
    for union, tab, _, _ in scenes:
        pr += tab[np.searchsorted(union, thr, 'left')]
    prec = np.zeros(41)
    for i in range(len(thr)):
        prec[i] = pr[i, 0] / (pr[i, 0] + pr[i, 1])
    for i in range(len(thr)):
        prec[i] = np.max(prec[i:])
    return float(off.get_mAP_R40(prec))


def official_ap(off, gt, dt):
    _, ap = off.get_official_eval_result(copy.deepcopy(gt), copy.deepcopy(dt), ['Car'])
    return float(ap[KEY]), (float(ap['Car_bev/easy_R40']), float(ap[KEY]), float(ap['Car_bev/hard_R40']))


def percentiles(values, extra=()):
    v = np.asarray(values, np.float64)
    out = {'n': int(len(v)), 'min': float(v.min()), 'max': float(v.max()), 'mean': float(v.mean())}
    for q in (1, 5, 25, 50, 75, 95, 99):
        out['p%d' % q] = float(np.percentile(v, q))
    for x in extra:
        out['share_le_%.4f' % x] = float((v <= x).mean())
    return out


# ----------------------------------------------------------------------------------------------- data

def load_infos(split, lidar_config):
    infos = pickle.load(open(ROOT / ('lyft_infos_%s.pkl' % split), 'rb'))
    return lyft_stub(lidar_config).filter_by_lidar_config(infos)


def scene_of_sample():
    samples = json.load(open(ROOT / 'data/sample.json'))
    scenes = json.load(open(ROOT / 'data/scene.json'))
    name = {s['token']: s['name'] for s in scenes}
    return {s['token']: name[s['scene_token']] for s in samples}


def host(info):
    return Path(info['lidar_path']).name.split('_')[0]


def group_by_scene(infos, scene_of):
    groups = {}
    for i, info in enumerate(infos):
        groups.setdefault(scene_of[info['token']], []).append(i)
    return dict(sorted(groups.items()))


def keep_frames_40():
    import yaml
    from pcdet.datasets.lyft import lyft_ring_pattern
    cfg = yaml.safe_load(open(O_L40_CFG))['DATA_CONFIGS']['LYFT_40BEAM']['KEEP_FRAMES']
    return set(lyft_ring_pattern.read_keep_list(cfg['LIST'], cfg['SHA256']))


def _points_in_car_boxes(job):
    """Worker: the keyframe's points (as LyftDataset.get_lidar_with_sweeps reads frame 0) inside each car box."""
    import torch
    torch.set_num_threads(1)
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    path, boxes = job
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    pts = np.fromfile(str(path), dtype=np.float32, count=-1)
    if pts.shape[0] % 5 != 0:
        pts = pts[: pts.shape[0] - (pts.shape[0] % 5)]
    pts = pts.reshape([-1, 5])[:, :3]
    mask = roiaware_pool3d_utils.points_in_boxes_cpu(pts, boxes[:, :7].astype(np.float32))
    return mask.sum(axis=1).astype(np.int64)


def gt_stats(infos, scene_of, pool, point_stride):
    """Per scene: frames, cars, cars per range bin, points per car box per bin (frames[::point_stride] of the set)."""
    per_scene = {}
    jobs, owners = [], []
    for k, info in enumerate(infos):
        car = info['gt_names'] == 'car'
        boxes = info['gt_boxes'][car]
        r = np.hypot(boxes[:, 0], boxes[:, 1])
        b = np.digitize(r, EDGES[1:-1], right=False)          # 0 = <5 m ... 14 = >=70 m
        s = per_scene.setdefault(scene_of[info['token']], {
            'frames': 0, 'cars': 0, 'bins': np.zeros(15, np.int64), 'pt_frames': 0,
            'pts': [[] for _ in range(15)]})
        s['frames'] += 1
        s['cars'] += int(car.sum())
        s['bins'] += np.bincount(b, minlength=15)
        if k % point_stride == 0:
            s['pt_frames'] += 1
            jobs.append((ROOT / info['lidar_path'], boxes))
            owners.append((scene_of[info['token']], b))
    for (scene, b), counts in zip(owners, pool.imap(_points_in_car_boxes, jobs, chunksize=16)):
        for j, c in zip(b, counts):
            per_scene[scene]['pts'][j].append(int(c))
    for s in per_scene.values():
        s['pts'] = [np.asarray(p, np.int64) for p in s['pts']]
    return dict(sorted(per_scene.items()))


def pooled(scenes):
    frames = sum(s['frames'] for s in scenes)
    bins = np.sum([s['bins'] for s in scenes], axis=0)
    pts = [np.concatenate([s['pts'][j] for s in scenes]) for j in range(15)]
    mid = np.concatenate([pts[j] for j in MID])
    return {
        'frames': int(frames), 'cars': int(bins.sum()), 'cars_per_frame': float(bins.sum() / frames),
        'bin_counts': bins.tolist(), 'bin_share': (bins / bins.sum()).tolist(),
        'bin_cars_per_frame': (bins / frames).tolist(),
        'pt_frames': int(sum(s['pt_frames'] for s in scenes)),
        'median_pts_per_bin': [float(np.median(p)) if len(p) else None for p in pts],
        'S1': float(bins.sum() / frames),
        'S2': float(bins[FAR].sum() / bins[IN_5_70].sum()),
        'S3': float(np.median(mid)) if len(mid) else None,
    }


def subset_stats(scenes, k=5):
    """S1, S2, S3 pooled over every k-subset of the scenes."""
    frames = np.array([s['frames'] for s in scenes])
    cars = np.array([s['bins'].sum() for s in scenes])
    far = np.array([s['bins'][FAR].sum() for s in scenes])
    near = np.array([s['bins'][IN_5_70].sum() for s in scenes])
    mid = [np.concatenate([s['pts'][j] for j in MID]) for s in scenes]
    out = {'S1': [], 'S2': [], 'S3': []}
    for c in itertools.combinations(range(len(scenes)), k):
        c = list(c)
        out['S1'].append(cars[c].sum() / frames[c].sum())
        out['S2'].append(far[c].sum() / near[c].sum())
        m = np.concatenate([mid[i] for i in c])
        out['S3'].append(float(np.median(m)) if len(m) else np.nan)
    return {key: np.asarray(v, np.float64) for key, v in out.items()}


def place(value, dist):
    p5, p95 = np.percentile(dist, 5), np.percentile(dist, 95)
    word = 'differs (below p5)' if value < p5 else ('differs (above p95)' if value > p95 else 'within')
    return {'value': float(value), 'p5': float(p5), 'p95': float(p95), 'share_le': float((dist <= value).mean()),
            'word': word}


# ----------------------------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pool = get_context('fork').Pool(args.workers)   # forked before the large infos are loaded
    t0 = time.time()
    log = []

    def say(msg):
        print(msg, flush=True); log.append(msg)

    off = kitti_eval_cpu.load_official_eval()       # stubs the CUDA IoU kernel before pcdet.datasets is imported
    scene_of = scene_of_sample()
    val_scenes = set(s.strip() for s in open(LYFT / 'ImageSets/val.txt') if s.strip())
    res = {'rows': {}, 'checks': {}, 'scenes': {}}

    # ---- evaluation sets and checks
    val = {pc: load_infos('val', pc) for pc in ('40', '64')}
    groups = {pc: group_by_scene(val[pc], scene_of) for pc in ('40', '64')}
    c3 = []
    for pc, n_sc, n_fr in (('40', 25, 3150), ('64', 5, 630)):
        g = groups[pc]
        hosts = {name: {host(val[pc][i]) for i in idx} for name, idx in g.items()}
        ok = (len(g) == n_sc and len(val[pc]) == n_fr and set(g) <= val_scenes
              and all(len(h) == 1 for h in hosts.values()))
        c3.append(ok)
        res['scenes'][pc] = {name: {'frames': len(idx), 'host': sorted(hosts[name])[0]} for name, idx in g.items()}
        say('check 3, Lyft-%s val: %d scenes, %d frames, in val.txt %s, one host per scene %s -> %s' % (
            pc, len(g), len(val[pc]), set(g) <= val_scenes, all(len(h) == 1 for h in hosts.values()), ok))

    tables = {}
    for key, job, wb, pc, pkl, logged in ROWS:
        det = pickle.load(open(pkl, 'rb'))
        infos = val[pc]
        ids_ok = len(det) == len(infos) and all(
            d['frame_id'] == Path(i['lidar_path']).stem for d, i in zip(det, infos))
        gt, dt = kitti_format(lyft_stub(pc), det, infos)
        full, emh = official_ap(off, gt, dt)
        frames = frame_tables(off, gt, dt)
        scenes = {name: scene_table([frames[i] for i in idx]) for name, idx in groups[pc].items()}
        names = list(scenes)
        mine_all = subset_ap(off, [scenes[n] for n in names])
        # check 2: the subset evaluator against the official evaluator on the same frames
        diffs = [abs(mine_all - full)]
        per_scene = {}
        for n in names:
            idx = groups[pc][n]
            o = official_ap(off, [gt[i] for i in idx], [dt[i] for i in idx])[0]
            m = subset_ap(off, [scenes[n]])
            diffs.append(abs(m - o))
            per_scene[n] = {'ap': m, 'valid_gt': scenes[n][3], 'frames': len(idx)}
        if pc == '40':
            rng = np.random.default_rng(20261220)
            for _ in range(3):
                pick = sorted(rng.choice(len(names), 5, replace=False).tolist())
                idx = [i for j in pick for i in groups[pc][names[j]]]
                o = official_ap(off, [gt[i] for i in idx], [dt[i] for i in idx])[0]
                diffs.append(abs(subset_ap(off, [scenes[names[j]] for j in pick]) - o))
        c1 = abs(full - logged) <= 0.05 and ids_ok and emh[0] == emh[1] == emh[2]
        c2 = max(diffs) <= 1e-6
        say('%s (%d, %s): official CPU %.4f, logged %.4f, |d| %.4f, ids %s, columns equal %s -> check 1 %s; '
            'subset evaluator max |d| %.2e over %d comparisons -> check 2 %s' % (
                key, job, wb, full, logged, abs(full - logged), ids_ok, emh[0] == emh[1] == emh[2], c1,
                max(diffs), len(diffs), c2))
        res['rows'][key] = {'train_job': job, 'wandb': wb, 'platform': pc, 'predictions': str(pkl),
                            'logged': logged, 'official_cpu': full, 'subset_all': mine_all,
                            'check1': bool(c1), 'check2': bool(c2), 'check2_max_abs': float(max(diffs)),
                            'per_scene': per_scene}
        tables[key] = scenes
    res['checks']['check3'] = bool(all(c3))
    say('elapsed %.0f s' % (time.time() - t0))

    # ---- analysis 1
    a1 = {}
    for key in ('OL40_s666', 'OL40_s667'):
        sc = [tables[key][n] for n in groups['40']]
        dist = [subset_ap(off, [sc[i] for i in c]) for c in itertools.combinations(range(len(sc)), 5)]
        a1[key] = percentiles(dist, O_L64_LOGGED)
        a1[key]['at_or_above_p5'] = {str(x): bool(x >= a1[key]['p5']) for x in O_L64_LOGGED}
        say('analysis 1 %s: %s' % (key, json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                                   for k, v in a1[key].items()})))
    ok1 = all(res['rows'][k]['check1'] and res['rows'][k]['check2'] for k in ('OL40_s666', 'OL40_s667')) \
        and res['checks']['check3']
    above = [x >= a1[k]['p5'] for k in a1 for x in O_L64_LOGGED]
    a1['word'] = ('not read (a check failed)' if not ok1 else
                  'five scenes of evaluation alone can move AP by the oracle difference' if all(above) else
                  'five scenes of evaluation alone do not explain it' if not any(above) else 'n.d.')
    say('analysis 1 reading: %s' % a1['word'])
    res['analysis1'] = a1

    # ---- analysis 2
    a2 = {'scenes': list(groups['64'])}
    signs = []
    for seed in ('s666', 's667'):
        o, n, a = (res['rows']['%s_%s' % (r, seed)]['per_scene'] for r in ('OL64', 'L40L64_none', 'L40L64_adabn'))
        rows = []
        for sc in groups['64']:
            rows.append({'scene': sc, 'valid_gt': o[sc]['valid_gt'], 'O_L64': o[sc]['ap'], 'as_trained': n[sc]['ap'],
                         'adabn': a[sc]['ap'], 'd': a[sc]['ap'] - o[sc]['ap'],
                         'as_trained_minus_O': n[sc]['ap'] - o[sc]['ap'], 'adabn_minus_as_trained':
                         a[sc]['ap'] - n[sc]['ap']})
        a2[seed] = rows
        signs.append((sum(r['d'] > 0 for r in rows), sum(r['d'] < 0 for r in rows)))
        for r in rows:
            say('analysis 2 %s %s: GT %d, O_L64 %.2f, as trained %.2f, AdaBN %.2f, d %+.2f' % (
                seed, r['scene'], r['valid_gt'], r['O_L64'], r['as_trained'], r['adabn'], r['d']))
    ok2 = all(res['rows'][k]['check1'] and res['rows'][k]['check2'] for k in res['rows'] if not k.startswith('OL40')) \
        and res['checks']['check3']
    a2['word'] = ('not read (a check failed)' if not ok2 else
                  'AdaBN is above the Lyft-64 oracle in most scenes' if all(p >= 4 for p, _ in signs) else
                  'below it in most scenes' if all(m >= 4 for _, m in signs) else 'scene-dependent, n.d.')
    a2['signs_pos_neg'] = signs
    say('analysis 2 reading: %s (d > 0 / d < 0 per seed: %s)' % (a2['word'], signs))
    res['analysis2'] = a2

    # ---- analysis 3
    train = {pc: load_infos('train', pc) for pc in ('40', '64')}
    keep = keep_frames_40()
    train['40'] = [i for i in train['40'] if Path(i['lidar_path']).stem in keep]
    assert len(train['40']) == len(keep) == 13926, (len(train['40']), len(keep))
    sets = {'L64_train': (train['64'], 1), 'L64_val': (val['64'], 1), 'L40_train': (train['40'], 4),
            'L40_val': (val['40'], 1)}
    stats = {}
    for name, (infos, stride) in sets.items():
        stats[name] = gt_stats(infos, scene_of, pool, stride)
        say('analysis 3 %s: %d frames, %d scenes, elapsed %.0f s' % (name, len(infos), len(stats[name]),
                                                                    time.time() - t0))
    a3 = {'bins': BIN_LABELS, 'sets': {}, 'per_scene_L64_val': {}, 'placement': {}}
    for name, per in stats.items():
        a3['sets'][name] = pooled(list(per.values()))
        a3['sets'][name]['scenes'] = len(per)
    for sc, s in stats['L64_val'].items():
        a3['per_scene_L64_val'][sc] = pooled([s])
    value = a3['sets']['L64_val']
    for ref, keys in (('L64_train', ('S1', 'S2', 'S3')), ('L40_val', ('S1', 'S2'))):
        dist = subset_stats(list(stats[ref].values()))
        a3['placement'][ref] = {k: place(value[k], dist[k]) for k in keys}
        a3['placement'][ref]['n_subsets'] = int(len(dist['S1']))
        for k in keys:
            say('analysis 3 Lyft-64 val against %s, %s: %s' % (ref, k, json.dumps(a3['placement'][ref][k])))
    res['analysis3'] = a3
    res['log'] = log
    res['elapsed_s'] = time.time() - t0
    json.dump(res, open(out / 'item139_lyft64_small_val.json', 'w'), indent=1, default=float)
    open(out / 'item139_lyft64_small_val.txt', 'w').write('\n'.join(log) + '\n')
    pool.close()
    say('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
