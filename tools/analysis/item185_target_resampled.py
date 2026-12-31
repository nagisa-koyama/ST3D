"""Item 185 (experiments_md 20261003_05 §5): does a target cloud without its scan pattern, at its own density, suit a detector that never learned one?

Evaluation only, no training. The target's preceding clouds are accumulated by ego motion alone (no label moves a point) and thinned at random back to
the single cloud's number of points in every 1.5 m range bin. S is the recorded cloud, R the resampled one; both go through the same detectors.

    pair  target        clouds in R                 deciding detector                                  beside it
    n2w   Waymo val     7 frames (0.6 s)            ACC, nuScenes accumulated (29354, 38469)           EQ, accumulated and thinned to one sweep's density
    w2n   nuScenes val  20 sweeps (1 s), distinct   L, Waymo thinned at random to nuScenes' density    P, Waymo thinned to nuScenes' scan pattern

    python analysis/item185_target_resampled.py check --pair n2w --out DIR      (CPU, a few frames)
    python analysis/item185_target_resampled.py run --pair n2w --out DIR [--stride 4]
    python analysis/item185_target_resampled.py read --out DIR
"""
import argparse
import copy
import pickle
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

BIN = 1.5                                  # metres, the range bins of the training rows' density histograms
MOVING = 1.0                               # m/s
RUN = '/storage/wandb/run-%s/files/ckpt/checkpoint_epoch_%d.pth'
ACC_CFG = 'cfgs/da-ieee-access/centerpoint-accum-procdepth-st3d-nuscenes2waymo.yaml'
L_CFG = 'cfgs/da-ieee-access/centerpoint-global-toponly-recount-latcount-waymo2nuscenes.yaml'
OUT = 'da-ieee-access/centerpoint-%s/%s/eval/epoch_%d/%s/result.pkl'
PAIRS = {
    'n2w': dict(cfg=ACC_CFG, sweeps=7, det={
        ('ACC', 666): (RUN % ('20261017_221151-dladrdz3', 20), OUT % (('accum-procdepth-st3d-nuscenes2waymo', 'i101_T_s666_29354_none', 20) + ('i101_T_s666_29354_none',))),
        ('ACC', 667): (RUN % ('20261206_225232-2ryzffgo', 20), OUT % (('accum-procdepth-st3d-nuscenes2waymo', 'i101_T_s667_38469_none', 20) + ('i101_T_s667_38469_none',))),
        ('EQ', 666): (RUN % ('20261221_180836-ooeu7a2n', 20), OUT % (('accum-procdepth-st3d-nuscenes2waymo', 'i143_w_eq_none_s666_41648', 20) + ('i143_w_eq_none_s666_41648',))),
        ('EQ', 667): (RUN % ('20261222_071020-6wfb69za', 20), OUT % (('accum-procdepth-st3d-nuscenes2waymo', 'i143_w_eq_none_s667_41649', 20) + ('i143_w_eq_none_s667_41649',)))}),
    'w2n': dict(cfg=L_CFG, sweeps=20, det={
        ('L', 666): (RUN % ('20261105_184654-06mp9qfk', 7), OUT % (('global-toponly-recount-latcount-waymo2nuscenes', 'i47BW_L_none_s666_31823', 7) + ('i47BW_L_none_s666_31823',))),
        ('L', 667): (RUN % ('20261105_202725-apim2jyc', 7), OUT % (('global-toponly-recount-latcount-waymo2nuscenes', 'i47BW_L_none_s667_31824', 7) + ('i47BW_L_none_s667_31824',))),
        ('P', 666): (RUN % ('20261008_212958-87h61vfd', 7), OUT % (('ringpattern-waymo2nuscenes', 'i47BW_P_none_s666_27807', 7) + ('i47BW_P_none_s666_27807',))),
        ('P', 667): (RUN % ('20261009_074254-bpertm50', 7), OUT % (('ringpattern-waymo2nuscenes', 'i47BW_P_none_s667_27840', 7) + ('i47BW_P_none_s667_27840',)))})}


def inside(points, shift, pcr):
    """Which points the detector sees: inside the grid after SHIFT_COOR."""
    p = points[:, :3] + np.asarray(shift, np.float32); return ((p >= np.asarray(pcr[:3])) & (p < np.asarray(pcr[3:]))).all(1)


def thin_to(one, acc, shift, pcr, rng):
    """`acc` (whose first block is `one`) thinned at random, every point alike, so that each range bin holds as many points inside the grid as in `one`."""
    assert len(acc) >= len(one) and np.array_equal(acc[:len(one), :3], one[:, :3]), 'the first block of the accumulated cloud is the single cloud'
    one, acc = one[inside(one, shift, pcr)], acc[inside(acc, shift, pcr)]
    b1, bn = [np.floor(np.hypot(p[:, 0] + shift[0], p[:, 1] + shift[1]) / BIN).astype(int) for p in (one, acc)]
    need = np.bincount(b1, minlength=bn.max() + 1 if len(bn) else 0); order = np.lexsort((rng.random(len(acc)), bn))
    start = np.concatenate([[0], np.cumsum(np.bincount(bn, minlength=len(need)))[:-1]]).astype(int)
    rank = np.arange(len(acc)) - start[bn[order]]; return acc[np.sort(order[rank < need[bn[order]]])]


def dataset(pair, sweeps, logger, cap=600000):
    """The eval-mode target set of the paper's scoring; with sweeps > 1 it returns R. The voxel cap is raised for both clouds (R fills more voxels)."""
    from pcdet.datasets import __all__ as DATASETS
    from analysis.item179_activations import load_cfg
    c = load_cfg(PAIRS[pair]['cfg']); b = copy.deepcopy(c.DATA_CONFIG_TAR); shift, pcr = list(b.SHIFT_COOR), list(b.POINT_CLOUD_RANGE)
    vox = [p for p in b.DATA_PROCESSOR if p.NAME == 'transform_points_to_voxels']; assert len(vox) == 1; vox[0].MAX_NUMBER_OF_VOXELS.test = cap
    b.MAX_SWEEPS = sweeps
    if pair == 'w2n':
        b.DEDUP_SWEEPS = True; b.INFO_PATH.test = ['nuscenes_infos_200sweeps_val.pkl']
    ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=c.CLASS_NAMES, root_path=None, training=False, logger=logger, model_ontology=c.get('ONTOLOGY', None))
    whole = ds.get_lidar_with_sweeps
    assert not getattr(ds, '_compensate', False) and getattr(ds, '_sweep_compensator', None) is None, 'a target label would move points'
    if sweeps > 1 and pair == 'n2w':
        def resampled(info):
            pc = info['point_cloud']; one = ds.get_lidar(pc['lidar_sequence'], pc['sample_idx'], info.get('num_points_of_each_lidar', None))
            return thin_to(one, whole(info), shift, pcr, np.random)
        ds.get_lidar_with_sweeps = resampled
    elif sweeps > 1:
        ds.get_lidar_with_sweeps = lambda index, max_sweeps=1: thin_to(whole(index, 1), whole(index, max_sweeps), shift, pcr, np.random)
    return ds


def truth(ds, pair, i, sweeps):
    """frame -> (Car boxes (n, 7) as the evaluation reads them, speed in m/s or nan, ego displacement over the accumulated clouds)."""
    info = ds.infos[i]
    if pair == 'w2n':
        from pcdet.datasets.nuscenes.nuscenes_dataset import distinct_real_sweeps
        m = info['gt_names'] == 'car'; v = np.asarray(info['gt_boxes_velocity'])[m, :2]; s = distinct_real_sweeps(info['sweeps'], info['lidar_path'])[:sweeps - 1]
        ego = float(np.linalg.norm(np.asarray(s[-1]['transform_matrix'])[:2, 3])) if len(s) else 0.0
        return Path(info['lidar_path']).stem, np.asarray(info['gt_boxes'])[m, :7].astype(np.float32), np.linalg.norm(v, axis=1), ego
    pc, a = info['point_cloud'], info['annos']; m = np.asarray(a['name']) == 'Vehicle'; box = np.asarray(a['gt_boxes_lidar'])[m][:, :7].astype(np.float32)
    seq, k = pc['lidar_sequence'], pc['sample_idx']; pose = np.asarray(info['pose']); at = lambda T, c: c @ T[:3, :3].T + T[:3, 3]  # noqa: E731
    speed = np.full(len(box), np.nan); other = next((ds._frame_index[seq, j] for j in (k - 3, k + 3) if (seq, j) in ds._frame_index), None)
    if other is not None:
        o = ds._sweep_infos[other]; where = {t: c for t, c in zip(o['annos']['obj_ids'], at(np.asarray(o['pose']), np.asarray(o['annos']['gt_boxes_lidar'])[:, :3]))}
        now = at(pose, box[:, :3]); ids = np.asarray(a['obj_ids'])[m]
        speed = np.array([np.linalg.norm(now[n, :2] - where[t][:2]) / 0.3 if t in where else np.nan for n, t in enumerate(ids)])
    past = [j for j in range(k - 1, k - sweeps, -1) if (seq, j) in ds._frame_index]
    ego = float(np.linalg.norm((np.asarray(ds._sweep_infos[ds._frame_index[seq, past[-1]]]['pose']) - pose)[:2, 3])) if past else 0.0
    return info['frame_id'], box, speed, ego


def run(a):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from torch.utils.data import DataLoader
    from analysis.item179_activations import SeededView, in_boxes, load_cfg
    a.out.mkdir(parents=True, exist_ok=True); logger, t0, spec = common_utils.create_logger(None, rank=0), time.time(), PAIRS[a.pair]; cfg = load_cfg(spec['cfg'])
    S, R = dataset(a.pair, 1, logger), dataset(a.pair, spec['sweeps'], logger); fid = (lambda i: i['frame_id']) if a.pair == 'n2w' else (lambda i: i['lidar_path'])
    assert [fid(i) for i in S.infos] == [fid(i) for i in R.infos]; idx = list(range(0, len(S), a.stride))[:a.limit]; models = {}
    for key, (ckpt, _) in spec['det'].items():
        m = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=S); m.load_params_from_file(filename=ckpt, logger=logger, to_cpu=False); models[key] = m.cuda().eval()
    load = lambda ds: DataLoader(SeededView(ds, idx), batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=ds.collate_batch)  # noqa: E731
    rec = {(k, c): {} for k in models for c in 'SR'}; gt, cars, frames = {}, [], []; shift = torch.tensor(R.dataset_cfg.SHIFT_COOR, dtype=torch.float32).cuda()
    with torch.no_grad():
        for n, (s, r) in enumerate(zip(load(S), load(R))):
            assert list(s['frame_id']) == list(r['frame_id']); pos = [int(i) for i in np.atleast_1d(s['item179_index'])]; load_data_to_gpu(s); load_data_to_gpu(r)
            for b, i in enumerate(pos):
                f, box, speed, ego = truth(R, a.pair, i, spec['sweeps']); assert f == s['frame_id'][b], (f, s['frame_id'][b]); gt[f] = (box, speed, ego)
                row = [s['voxel_coords'][:, 0].eq(b).sum().item(), r['voxel_coords'][:, 0].eq(b).sum().item(), ego]; g = torch.tensor(box).cuda(); g[:, :3] += shift; cols = []
                for d in (s, r):
                    p = d['points'][d['points'][:, 0] == b][:, 1:4]; p = p[(p[:, 2] >= -2) & (p[:, 2] < 4)]; row.append(len(p))
                    m = in_boxes(p, g, 0.0, 0.0); lev = torch.floor((p[:, 2] + 2) / 0.05).long(); hit = torch.zeros(len(g), 121, device=p.device)
                    hit.index_add_(1, lev, m.float()); cols += [m.sum(1).float(), (hit > 0).sum(1).float()]
                frames.append(row); cars.append(torch.stack([g[:, :2].norm(dim=1)] + cols, 1).cpu().numpy())
            for k, m in models.items():
                for c, d in (('S', s), ('R', r)):
                    pred, _ = m(dict(d))
                    for q in S.generate_prediction_dicts(d, pred, cfg.CLASS_NAMES):
                        w = q['name'] == 'Car'; rec[k, c][q['frame_id']] = (q['boxes_lidar'][w].astype(np.float32), q['score'][w].astype(np.float32))
            if n % 50 == 0:
                logger.info('[item185] %d/%d frames, %.0f min' % (len(gt), len(idx), (time.time() - t0) / 60))
    pickle.dump({'rec': rec, 'gt': gt, 'cars': np.concatenate(cars), 'frames': np.array(frames)}, open(a.out / (a.pair + '.pkl'), 'wb')); logger.info('[item185] done')


def check(a):
    """No GPU, no detector: the two clouds of a few frames, saved for a look, and the counts that must agree."""
    from pcdet.utils import common_utils
    a.out.mkdir(parents=True, exist_ok=True); logger, sweeps = common_utils.create_logger(None, rank=0), PAIRS[a.pair]['sweeps']; S, R = dataset(a.pair, 1, logger), dataset(a.pair, sweeps, logger); keep = {}
    shift, pcr = S.dataset_cfg.SHIFT_COOR, S.dataset_cfg.POINT_CLOUD_RANGE; one_arg = a.pair == 'n2w'
    for i in list(range(0, len(S), max(len(S) // 12, 1)))[:12]:
        np.random.seed(i); s, r = [(d.get_lidar_with_sweeps(d.infos[i]) if one_arg else d.get_lidar_with_sweeps(i, k)) for d, k in ((S, 1), (R, sweeps))]; s = s[inside(s, shift, pcr)]
        f, box, speed, ego = truth(R, a.pair, i, sweeps); b1, b2 = [np.bincount(np.floor(np.hypot(p[:, 0], p[:, 1]) / BIN).astype(int), minlength=80) for p in (s, r)]
        same = len(np.intersect1d(s[:, 0], r[:, 0])) / len(s); assert np.array_equal(b1, b2)
        print('%s  points %d = %d, of R from the present cloud %.2f, cars %d (moving %d, speed unknown %d), ego moved %.2f m' % (f, len(s), len(r), same, len(box), (speed > MOVING).sum(), np.isnan(speed).sum(), ego), flush=True)
        keep[f] = dict(S=s[:, :3], R=r[:, :3], box=box, speed=speed, ego=ego)
    pickle.dump(keep, open(a.out / ('clouds_%s.pkl' % a.pair), 'wb'))


def read(a):
    import item182_waymo_gap_by_car as I
    import waymo_target_residual as W
    for pair, spec in PAIRS.items():
        if not (a.out / (pair + '.pkl')).exists():
            continue
        d = pickle.load(open(a.out / (pair + '.pkl'), 'rb')); gt, rec = d['gt'], dict(d['rec']); fids = list(gt); n = sum(len(gt[f][0]) for f in fids); fr, cars = d['frames'], d['cars']
        print('\n## %s: %d frames, %d cars; points in the grid S %.0f, R %.0f; voxels S %.0f, R %.0f (most %d); ego moves %.1f m (median)' % (
            pair, len(fids), n, *fr[:, 3:5].mean(0), *fr[:, :2].mean(0), fr[:, :2].max(), np.median(fr[:, 2])))
        rng = np.concatenate([np.hypot(gt[f][0][:, 0], gt[f][0][:, 1]) for f in fids]); speed = np.concatenate([gt[f][1] for f in fids]); ego = np.concatenate([[gt[f][2]] * len(gt[f][0]) for f in fids])
        groups = {'all': rng >= 0, '0-20 m': rng < 20, '20-35 m': (rng >= 20) & (rng < 35), '35-50 m': (rng >= 35) & (rng < 50), '50+ m': rng >= 50, 'static': speed <= MOVING, 'moving': speed > MOVING,
                  'speed unknown': np.isnan(speed), 'ego < 1 m': ego < 1, 'ego >= 1 m': ego >= 1}
        print('points / distinct 5 cm heights per car with 5 or more points in S:')
        for g, m in groups.items():
            q = cars[m & (cars[:, 1] >= 5)]; print('  %-14s cars %6d  S %.1f / %.2f  R %.1f / %.2f' % ((g, m.sum()) + (tuple(q[:, 1:].mean(0)) if len(q) else (0,) * 4)))
        for k, (_, p) in spec['det'].items():
            p = TOOLS.parent / 'output' / p; keep = set(fids)
            rec[k, 'saved'] = {r['frame_id']: (r['boxes_lidar'][r['name'] == 'Car'].astype(np.float32), r['score'][r['name'] == 'Car']) for r in pickle.load(open(p, 'rb')) if r['frame_id'] in keep}
        off = np.concatenate([[0], np.cumsum([len(gt[f][0]) for f in fids])]); rep = np.zeros
        for thr in (0.7, 0.5):
            ap, cred = {}, {}
            for (k, c), v in rec.items():
                sc, tp, own = [], [], []
                for j, f in enumerate(fids):
                    m = W.greedy_match(gt[f][0], v[f][0], v[f][1], thr)[0]; sc.append(v[f][1]); tp.append(m >= 0); own.append(np.where(m >= 0, m + off[j], -1))
                sc, tp, own = [np.concatenate(x) for x in (sc, tp, own)]; ap[k, c] = I.ap_r40(sc, tp, n); e = rep(n); w = I.interpolated_credit(sc, tp, n); e[own[tp]] = w[tp]; cred[k, c] = 100 * e / n
            names = list(dict.fromkeys(k[0] for k in spec['det'])); both = lambda f: ' / '.join('%.2f' % f(s) for s in (666, 667))  # noqa: E731
            print('\n# %s, Car BEV AP at IoU %.1f, seeds 666 / 667\n| detector | saved | S | R | R - S |\n|---|---|---|---|---|' % (pair, thr))
            for x in names:
                g = lambda s, c, x=x: ap[(x, s), c]  # noqa: E731
                print('| %s | %s | %s | %s | %s |' % (x, both(lambda s: g(s, 'saved')), both(lambda s: g(s, 'S')), both(lambda s: g(s, 'R')), both(lambda s: g(s, 'R') - g(s, 'S'))))
            print('\nR - S by car (contributions in AP, they add up over a partition)\n| cars | %s |\n|%s' % (' | '.join(names), '---|' * (1 + len(names))))
            for g, m in groups.items():
                print('| %s | %s |' % (g, ' | '.join(both(lambda s: (cred[(x, s), 'R'] - cred[(x, s), 'S'])[m].sum()) for x in names)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['check', 'run', 'read']); p.add_argument('--pair', choices=list(PAIRS)); p.add_argument('--out', type=Path, default=Path('/storage/item185'))
    p.add_argument('--stride', type=int, default=4); p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=7); p.add_argument('--limit', type=int, default=None)
    a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis')); {'check': check, 'run': run, 'read': read}[a.mode](a)
