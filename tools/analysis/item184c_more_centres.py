"""Item 184 C (experiments_md 20261003_05 §5): do IA-SSD detectors trained on nuScenes gain on Waymo from four times as many centres at test, and more than the Waymo oracle?

ANALYSIS, evaluation only, no training, stored statistics. Pair nuScenes->Waymo (development and factor swap). TT is the ordinary evaluation, N4 takes the
authors' Waymo numbers of centres (16,384 / 4,096 / 2,048 / 1,024) in place of a quarter of them in the layers 1 to 4, at test alone, as in item 184 B.
O: Waymo oracle; A1: nuScenes single frames; EQ: accumulated, thinned to a single frame's density; R: accumulated.

    python analysis/item184c_more_centres.py run --out DIR --seed 666 [--stride 4]      saves every 50 batches and goes on from there
    python analysis/item184c_more_centres.py read --out DIR
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

from analysis.item184_component_swap import EVAL, load_part, save_part  # noqa: E402

RUN = '/storage/wandb/run-%s/files/ckpt/checkpoint_epoch_%d.pth'
GROUPS = {'waymo': (EVAL, ['O']), 'nuscenes': ('cfgs/da-ieee-access-analysis/item167/iassd-pb-evalonly-n2w.yaml', ['A1', 'EQ', 'R'])}      # the box coder's sizes and the height offset are the source's
CKPT = {('O', 666): RUN % ('20261024_183905-tklg8atn', 7), ('O', 667): RUN % ('20261027_211417-ydu21r0p', 7), ('A1', 666): RUN % ('20261024_185550-qmjuvxoe', 20), ('A1', 667): RUN % ('20261025_050355-pvpn0cye', 20),
        ('EQ', 666): RUN % ('20261227_114555-adqdeb4i', 20), ('EQ', 667): RUN % ('20261227_114543-rg77hlt5', 20), ('R', 666): RUN % ('20261217_132754-e1u7g0uf', 20), ('R', 667): RUN % ('20261217_132755-n7w4v1sf', 20)}
ARMS, ROWS = ('TT', 'N4'), ('O', 'A1', 'EQ', 'R')


def same_boxes(x, y):
    import torch
    return all(torch.equal(a['pred_boxes'], b['pred_boxes']) and torch.equal(a['pred_scores'], b['pred_scores']) for a, b in zip(x, y))


def run(a):
    import copy
    import torch
    from pcdet.datasets import __all__ as DATASETS
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from analysis.item179_activations import load_cfg
    from analysis.item184_component_swap import Swap, loader
    a.out.mkdir(parents=True, exist_ok=True); logger, t0 = common_utils.create_logger(None, rank=0), time.time(); part = a.out / ('c_%d.part.pkl' % a.seed); same = dict(stride=a.stride, batch=a.batch, limit=a.limit, ckpt={r: CKPT[r, a.seed] for r in ROWS})
    st = load_part(part, **same) or dict(same=same, k={g: 0 for g in GROUPS}, rec={(r, x): {} for r in ROWS for x in ARMS}, sec={(r, x): [] for r in ROWS for x in ARMS})
    with torch.no_grad():
        for g, (path, rows) in GROUPS.items():
            cfg = load_cfg(path); b = copy.deepcopy(cfg.DATA_CONFIG_TAR); ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=cfg.CLASS_NAMES, root_path=None, training=False, logger=logger, model_ontology=cfg.get('ONTOLOGY', None))
            idx = list(range(0, len(ds), a.stride))[:a.limit]; swaps = {}
            for r in rows:
                m = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds); m.load_params_from_file(filename=CKPT[r, a.seed], logger=logger, to_cpu=False); m.cuda().eval()
                t = next(iter(loader(ds, idx[:a.batch], a.batch, 1))); load_data_to_gpu(t); plain = m(dict(t))[0]; swaps[r] = Swap(m); assert same_boxes(plain, swaps[r]('TT', t, t)[0][0]), r
                more = swaps[r]('N4', t, t)[1]['encoder_xyz']; assert [more[l].shape[1] for l in (1, 2, 3, 4)] == [16384, 4096, 2048, 1024], [x.shape for x in more]; assert same_boxes(plain, swaps[r]('TT', t, t)[0][0]), r
            logger.info('[item184c] %s: identity passed for %s, %d frames, from batch %d' % (g, rows, len(idx), st['k'][g]))
            for k, t in enumerate(loader(ds, idx[st['k'][g] * a.batch:], a.batch, a.workers), st['k'][g]):
                load_data_to_gpu(t)
                for r in rows:
                    for x in ARMS:
                        torch.cuda.synchronize(); s = time.time(); pred = swaps[r](x, t, t)[0][0]; torch.cuda.synchronize(); st['sec'][r, x].append((time.time() - s) / t['batch_size'])
                        for q in ds.generate_prediction_dicts(t, pred, cfg.CLASS_NAMES):
                            c = q['name'] == 'Car'; st['rec'][r, x][q['frame_id']] = (q['boxes_lidar'][c].astype(np.float32), q['score'][c].astype(np.float32))
                if k % 50 == 49:
                    st['k'][g] = k + 1; save_part(part, st); logger.info('[item184c] %s %d/%d frames, %.0f min' % (g, len(st['rec'][rows[0], 'TT']), len(idx), (time.time() - t0) / 60))
            st['k'][g] = len(idx) // a.batch + 1; save_part(part, st)
    pickle.dump(st, open(a.out / ('c_%d.pkl' % a.seed), 'wb')); part.unlink(missing_ok=True); logger.info('[item184c] done, %.0f min' % ((time.time() - t0) / 60))


def read(a):
    import item182_waymo_gap_by_car as I
    import item184_iassd_left_by_range as A
    import waymo_target_residual as W
    gt = np.load('/home/koyama/data/item182/gt.npz', allow_pickle=True)['gt'].item(); ap = {}; seeds = [s for s in (666, 667) if (a.out / ('c_%d.pkl' % s)).exists()]; cut = {}
    for s in seeds:
        d = pickle.load(open(a.out / ('c_%d.pkl' % s), 'rb')); rec = dict(d['rec']); fids = list(rec['O', 'TT']); keep = set(fids); assert all(set(v) == keep for v in rec.values()); n = sum(len(gt[f]) for f in fids)
        for r in ROWS:
            rec[r, 'saved'] = {q['frame_id']: (q['boxes_lidar'][q['name'] == 'Car'].astype(np.float32), q['score'][q['name'] == 'Car']) for q in pickle.load(open(TOOLS.parent / 'output' / A.ROWS[r][s], 'rb')) if q['frame_id'] in keep}
        off = np.concatenate([[0], np.cumsum([len(gt[f]) for f in fids])]); dist = np.concatenate([np.hypot(gt[f][:, 0], gt[f][:, 1]) for f in fids])
        for (r, x), v in rec.items():
            for thr in (0.7, 0.5):
                own = np.concatenate([np.where(m >= 0, m + off[j], -1) for j, f in enumerate(fids) for m in [W.greedy_match(gt[f], v[f][0], v[f][1], thr)[0]]]); sc = np.concatenate([v[f][1] for f in fids]); tp = own >= 0
                ap[r, x, s, thr] = I.ap_r40(sc, tp, n); e = np.zeros(n); e[own[tp]] = I.interpolated_credit(sc, tp, n)[tp]; cut[r, x, s, thr] = [100 * e[(dist >= lo) & (dist < hi)].sum() / n for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 1e9))]
        print('seed %d, %d frames, %d cars; ms per frame TT / N4: %s' % (s, len(fids), n, '  '.join('%s %.0f / %.0f' % (r, *[1000 * np.median(d['sec'][r, x]) for x in ARMS]) for r in ROWS)))
    two = lambda f: ' / '.join('%.2f' % f(s) for s in seeds)  # noqa: E731
    for thr in (0.7, 0.5):
        print('\n# Car BEV AP at IoU %.1f, seeds %s\n| detector | saved | TT | N4 | N4 - TT | by distance 0-20, 20-35, 35-50, 50+ m (mean) |\n|---|---|---|---|---|---|' % (thr, seeds))
        for r in ROWS:
            g = lambda x, s: ap[r, x, s, thr]  # noqa: E731
            print('| %s | %s | %s | %s | %s | %s |' % (r, two(lambda s: g('saved', s)), two(lambda s: g('TT', s)), two(lambda s: g('N4', s)), two(lambda s: g('N4', s) - g('TT', s)),
                                                      ', '.join('%+.2f' % np.mean([cut[r, 'N4', s, thr][i] - cut[r, 'TT', s, thr][i] for s in seeds]) for i in range(4))))
        print('\n| gap | TT | N4 | closed by N4 |\n|---|---|---|---|')
        for x, y in (('O', 'R'), ('O', 'EQ'), ('O', 'A1'), ('R', 'A1')):
            g = lambda arm, s: ap[x, arm, s, thr] - ap[y, arm, s, thr]  # noqa: E731
            print('| %s - %s | %s | %s | %s |' % (x, y, two(lambda s: g('TT', s)), two(lambda s: g('N4', s)), two(lambda s: g('TT', s) - g('N4', s))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['run', 'read']); p.add_argument('--out', type=Path, default=Path('/storage/item184')); p.add_argument('--seed', type=int, default=666); p.add_argument('--stride', type=int, default=4)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=8); p.add_argument('--limit', type=int, default=None); a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis')); {'run': run, 'read': read}[a.mode](a)
