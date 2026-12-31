"""Item 184 B (experiments_md 20261003_05 §5): which part of IA-SSD's first layer carries the scan-pattern cost, the centres or the neighbours?

ANALYSIS ONLY (nuScenes' pattern on Waymo; the detectors were trained on Waymo labels). Evaluation only, nothing is trained. P was trained on Waymo
clouds thinned to nuScenes' scan pattern, L on clouds of the same density thinned at random. Both lose accuracy on the recorded cloud, P more; the
scan-pattern cost is AP(L) - AP(P). Layer 1 samples centres from a cloud (farthest point sampling) and groups the neighbours of each centre. Every
Waymo val frame is loaded twice, as recorded (T) and thinned as the detector's own training clouds (O), and the two parts take either cloud:

    arm   centres  neighbours
    TT    T        T            the ordinary evaluation
    OT    own      T
    TO    T        own          a centre always belongs to its own group (`with_self`)
    OO    own      own          the detector on its own kind of cloud
    CAP   T        T            up to 64 / 128 neighbours per ball in layer 1 in place of 16 / 32
    N4    T        T            4 times as many centres in the layers 1 to 4

`none` keeps the stored statistics, `ada` re-estimates every BatchNorm on 1,000 Waymo TRAIN frames passed through the SAME arm (no label).

    python analysis/item184_component_swap.py run --out DIR --row P --seed 666 [--stride 4] [--stats 1000]
    python analysis/item184_component_swap.py read --out DIR

`run` saves the statistics and every 50 batches to <row>_<seed>.part.pkl and goes on from there when it is started again.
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
import torch  # noqa: E402

RUN = '/storage/wandb/run-%s/files/ckpt/checkpoint_epoch_7.pth'
CKPT = {('P', 666): RUN % '20261225_071816-2727yiry', ('P', 667): RUN % '20261225_071817-tmaqsy4p',
        ('L', 666): RUN % '20261208_001504-nx0v2dmh', ('L', 667): RUN % '20261214_221823-5mewk3br'}
EVAL = 'cfgs/da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo.yaml'
OWN = {'P': 'cfgs/da-ieee-access-analysis/item156/iassd-ringpattern-pb20480-waymo2nuscenes.yaml', 'L': 'cfgs/da-ieee-access-analysis/item112/iassd-latcount-pb-waymo2nuscenes.yaml'}
ARMS = {'TT': 'TT', 'OT': 'OT', 'TO': 'TO', 'OO': 'OO', 'CAP': 'TT', 'N4': 'TT'}      # clouds of (centres, neighbours)
BINS, MAX_DIST = 50, 75.0
SAVED = {('P', 'none'): 'i160_W_Pn_none_%s_s%d', ('P', 'ada'): 'i160_W_Pn_target_%s_s%d', ('L', 'none'): 'i160_W_L_none_%s_s%d', ('L', 'ada'): 'i160_W_L_target_%s_s%d'}
JOB = {('P', 666): 42811, ('P', 667): 42812, ('L', 666): 38634, ('L', 667): 40093}


def with_self(y, radius):
    """(B, 3, M, K) neighbours relative to their centre, for centres that are not points of the grouped cloud: an entry outside the ball (the query's
    index 0 where the ball is empty) and a repeated last entry (the ball holds fewer than K) become the centre itself. A full ball is unchanged."""
    y = y.clone(); y.masked_fill_((y.norm(dim=1, keepdim=True) > radius * 1.001), 0.0)
    rep = (y[..., -1] == y[..., 0]).all(1, keepdim=True); y[..., -1] = torch.where(rep, torch.zeros_like(y[..., -1]), y[..., -1]); return y


class Swap:
    """Runs the network with the first layer's centres and neighbours from two clouds of the same frames."""

    def __init__(self, model):
        from pcdet.ops.pointnet2.pointnet2_batch_iassd import pointnet2_utils
        self.model, self.sa, self.u = model, model.backbone_3d.SA_modules, pointnet2_utils
        self.first, self.arm, self.centres = self.sa[0].forward, None, None; self.sa[0].forward = self._layer1
        for g in self.sa[0].groupers:
            g.register_forward_hook(lambda m, x, y: with_self(y, m.radius) if self.arm == 'TO' else y)

    def _layer1(self, xyz, features=None, cls_features=None, ctr_xyz=None, **kw):
        assert features is None and ctr_xyz is None
        n = self.sa[0].npoint_list[0]; idx = self.u.furthest_point_sample(self.centres.contiguous(), n)
        c = self.u.gather_operation(self.centres.transpose(1, 2).contiguous(), idx).transpose(1, 2).contiguous()
        return self.first(xyz, None, cls_features, ctr_xyz=c)

    def __call__(self, arm, t, own):
        """Batch dictionaries on the GPU, `points` (B * N, 4). Returns the network's output for the arm and the batch it filled."""
        cloud = {'T': t['points'], 'O': own['points']}; b = dict(t); b['points'] = cloud[ARMS[arm][1]]; c = cloud[ARMS[arm][0]]
        self.centres, self.arm = c[:, 1:4].reshape(t['batch_size'], -1, 3), arm; keep = [(g, g.nsample) for g in self.sa[0].groupers], [(m, list(m.npoint_list)) for m in self.sa[:4]]
        try:
            if arm == 'CAP':
                for g, n in keep[0]:
                    g.nsample = 4 * n
            if arm == 'N4':
                for m, n in keep[1]:
                    m.npoint_list = [4 * k for k in n]
            return self.model(b), b
        finally:
            for g, n in keep[0]:
                g.nsample = n
            for m, n in keep[1]:
                m.npoint_list = n


def save_part(path, state):
    """Written beside and renamed, so that a job cut while writing leaves the previous part."""
    tmp = path.with_suffix('.tmp'); pickle.dump(state, open(tmp, 'wb')); tmp.replace(path)


def load_part(path, **same):
    """The saved part, or None. It must come from the same run settings."""
    if not path.exists():
        return None
    d = pickle.load(open(path, 'rb')); assert d['same'] == same, 'the part %s belongs to other settings: %s' % (path, d['same']); return d


def dataset(kind, split, rates, logger):
    """Eval-mode Waymo set: 'T' the recorded cloud of the paper's scoring, 'P' / 'L' the training block of that detector."""
    from pcdet.datasets import __all__ as DATASETS
    from analysis.item179_activations import load_cfg
    c = load_cfg(EVAL if kind == 'T' else OWN[kind]); b = copy.deepcopy(c['DATA_CONFIG_TAR' if kind == 'T' else 'DATA_CONFIG'])
    if split == 'train':
        b.DATA_SPLIT['test'] = b.DATA_SPLIT['train']      # Waymo has no INFO_PATH; as adabn_utils.train_split_stats_loader (31,617 frames)
    if kind == 'P':
        b.RING_PATTERN.APPLY_AT_EVAL = True
    ds = DATASETS[b.DATASET](dataset_cfg=b, class_names=c.CLASS_NAMES, root_path=None, training=False, logger=logger, model_ontology=c.get('ONTOLOGY', None))
    assert (ds.ring_pattern_cfg is not None) == (kind == 'P')
    if kind == 'L' and rates is not None:
        ds.data_processor.set_hist_dist(rates['src'], rates['tgt'], max_dist=MAX_DIST)
    return ds


def loader(ds, idx, batch, workers):
    from torch.utils.data import DataLoader
    from analysis.item179_activations import SeededView
    return DataLoader(SeededView(ds, idx), batch_size=batch, shuffle=False, num_workers=workers, collate_fn=ds.collate_batch)


def measure_rates(path, workers, logger, frames=1000):
    """L's per-bin histograms, as its training measured them: TOP's cloud (src) and the scan-pattern cloud (tgt), distinct points inside the grid."""
    from pcdet.utils.adabn_utils import strided
    if path.exists():
        return dict(np.load(path))
    out = {}
    for name, kind in (('src', 'L'), ('tgt', 'P')):
        ds = dataset(kind, 'train', None, logger); h = np.zeros(BINS)
        ds.data_processor.data_processor_queue = ds.data_processor.data_processor_queue[:1]      # the range crop only, before the point budget
        for b in loader(ds, strided(len(ds), frames), 4, workers):
            h += np.histogram(np.clip(np.hypot(b['points'][:, 1], b['points'][:, 2]), 0, MAX_DIST - 1e-4), bins=np.linspace(0, MAX_DIST, BINS + 1))[0]
        out[name] = h / frames
    q = out['tgt'] / np.maximum(out['src'], 1e-9); logger.info('[item184] rate %.3f..%.3f (38634 logged 0.06..1.00), %.0f and %.0f points' % (q.min(), q.max(), out['src'].sum(), out['tgt'].sum()))
    np.savez(path, **out); return out


@torch.no_grad()
def run(a):
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import adabn_utils, common_utils
    from analysis.item179_activations import distinct_points_in, get_stats, in_boxes, load_cfg, set_stats
    a.out.mkdir(parents=True, exist_ok=True); logger, cfg, t0 = common_utils.create_logger(None, rank=0), load_cfg(EVAL), time.time()
    rates = measure_rates(a.out / 'rates.npz', a.workers, logger) if a.row == 'L' else None
    T, own = dataset('T', 'val', None, logger), dataset(a.row, 'val', rates, logger); assert [i['frame_id'] for i in T.infos] == [i['frame_id'] for i in own.infos]
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=T); model.load_params_from_file(filename=CKPT[a.row, a.seed], logger=logger, to_cpu=False)
    model.cuda().eval(); idx = list(range(0, len(T), a.stride))[:a.limit]; stats = {'none': get_stats(model)}

    def pairs(x, y, ids):
        for t, o in zip(loader(x, ids, a.batch, a.workers), loader(y, ids, a.batch, a.workers)):
            load_data_to_gpu(t); load_data_to_gpu(o); assert list(t['frame_id']) == list(o['frame_id']); yield t, o
    # identity: the patched layer gives the ordinary network on either cloud
    t, o = next(pairs(T, own, idx[:a.batch])); plain = [model(dict(t))[0], model(dict(o))[0]]; swap = Swap(model)
    for arm, ref in (('TT', plain[0]), ('OO', plain[1])):
        got = swap(arm, t, o)[0][0]; assert all(torch.equal(x['pred_boxes'], y['pred_boxes']) and torch.equal(x['pred_scores'], y['pred_scores']) for x, y in zip(got, ref)), arm
    n = [torch.unique(c['points'], dim=0).shape[0] / a.batch for c in (t, o)]; inside = torch.unique(torch.cat([t['points'], o['points']]), dim=0).shape[0] / a.batch - n[0]
    logger.info('[item184] identity passed; distinct points per frame: recorded %.0f, own %.0f, own points missing from the recorded cloud %.1f' % (n[0], n[1], inside))
    part, same = a.out / ('%s_%d.part.pkl' % (a.row, a.seed)), dict(ckpt=CKPT[a.row, a.seed], stride=a.stride, stats=a.stats, batch=a.batch, limit=a.limit); old = load_part(part, **same)
    if old:
        stats = old['stats']; logger.info('[item184] goes on from batch %d of %s' % (old['k'], part))
    if a.stats and not old:
        Tt, ot = dataset('T', 'train', None, logger), dataset(a.row, 'train', rates, logger); cache = []
        for t, o in pairs(Tt, ot, adabn_utils.strided(len(Tt), a.stats)):
            cache.append((t['points'].cpu(), o['points'].cpu(), t['batch_size']))
        for arm in ARMS:
            set_stats(model, stats['none'])

            class View:
                def __iter__(self):
                    for p, q, b in cache:
                        yield {'t': {'points': p.cuda(), 'batch_size': b, 'frame_id': [''] * b}, 'o': {'points': q.cuda(), 'batch_size': b}}

                def __len__(self):
                    return len(cache)
            fwd = model.forward; model.forward = lambda x, arm=arm: _stats_forward(model, swap, arm, x)      # reestimate_bn calls model(batch)
            try:
                adabn_utils.reestimate_bn(model, View(), None, to_gpu=False)
            finally:
                model.forward = fwd
            stats['ada_' + arm] = get_stats(model)
        logger.info('[item184] statistics of %d arms, %.0f min' % (len(ARMS), (time.time() - t0) / 60)); del cache
    rec = {(m, arm): {} for m in (['none', 'ada'] if a.stats else ['none']) for arm in ARMS}; cars = {arm: [] for arm in ARMS}
    cpu, start = {k: {n: tuple(x.cpu() for x in v) for n, v in d.items()} for k, d in stats.items()}, 0
    if old:
        rec, cars, start = old['rec'], old['cars'], old['k']
    elif a.stats:
        save_part(part, dict(same=same, stats=cpu, rec=rec, cars=cars, k=0))
    for k, (t, o) in enumerate(pairs(T, own, idx[start * a.batch:]), start):
        for m, arm in rec:
            set_stats(model, stats['none' if m == 'none' else 'ada_' + arm]); (pred, _), b = swap(arm, t, o)
            for r in T.generate_prediction_dicts(t, pred, cfg.CLASS_NAMES):
                c = r['name'] == 'Car'; rec[m, arm][r['frame_id']] = (r['boxes_lidar'][c].astype(np.float32), r['score'][c].astype(np.float32))
            if m == 'none':
                for i in range(t['batch_size']):
                    g = t['gt_boxes'][i]; g = g[(g[:, 7] == 1) & (g[:, 3] > 0)]
                    if len(g):
                        cnt = [in_boxes(b['encoder_xyz'][l][i], g[:, :7], 0.1, 0.1).sum(1).float() for l in (1, 2, 3, 4)]
                        pts = [distinct_points_in(c['points'].view(t['batch_size'], -1, 4)[i, :, 1:4], g[:, :7]).float() for c in (t, o)]
                        cars[arm].append(torch.stack([g[:, :2].norm(dim=1)] + pts + cnt, 1).cpu().numpy())
        if k % 50 == 49:
            save_part(part, dict(same=same, stats=cpu, rec=rec, cars=cars, k=k + 1))
        if k % 50 == 0:
            logger.info('[item184] %d/%d frames, %.0f min' % (len(rec['none', 'TT']), len(idx), (time.time() - t0) / 60))
    pickle.dump({'rec': rec, 'cars': {k: np.concatenate(v) for k, v in cars.items()}}, open(a.out / ('%s_%d.pkl' % (a.row, a.seed)), 'wb')); part.unlink(missing_ok=True); logger.info('[item184] done')


def _stats_forward(model, swap, arm, x):
    """The network without its post-processing, as reestimate_bn needs it. `model.forward` is replaced while this runs, so call the class's own."""
    own = type(model).forward.__get__(model); hold, model.forward = model.forward, own
    try:
        return swap(arm, x['t'], x['o'])[0]
    finally:
        model.forward = hold


def read(a):
    import item182_waymo_gap_by_car as I
    import waymo_target_residual as W
    gt = np.load('/home/koyama/data/item182/gt.npz', allow_pickle=True)['gt'].item(); ap, rows = {}, [k for k in CKPT if (a.out / ('%s_%d.pkl' % k)).exists()]
    for row, seed in rows:
        d = pickle.load(open(a.out / ('%s_%d.pkl' % (row, seed)), 'rb')); fids = list(d['rec']['none', 'TT']); n = sum(len(gt[f]) for f in fids); rec = dict(d['rec'])
        for m in {k[0] for k in rec}:
            t = SAVED[row, m] % (JOB[row, seed], seed); p = TOOLS.parent / 'output' / I.tag('da-ieee-access-analysis/item97/iassd-pb-evalonly-on-waymo/', 7, t); keep = set(fids)
            rec[m, 'saved'] = {r['frame_id']: (r['boxes_lidar'][r['name'] == 'Car'].astype(np.float32), r['score'][r['name'] == 'Car']) for r in pickle.load(open(p, 'rb')) if r['frame_id'] in keep}
        for (m, arm), v in rec.items():
            for thr in (0.7, 0.5):
                tp = np.concatenate([W.greedy_match(gt[f], v[f][0], v[f][1], thr)[0] >= 0 for f in fids]); ap[row, seed, m, arm, thr] = I.ap_r40(np.concatenate([v[f][1] for f in fids]), tp, n)
        print('\n%s %d, %d frames, %d cars. Per car with 5 or more recorded points: points recorded / own, centres of layers 1-4' % (row, seed, len(fids), n))
        for arm, c in d['cars'].items():
            for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 80)):
                q = c[(c[:, 1] >= 5) & (c[:, 0] >= lo) & (c[:, 0] < hi)]; print('  %-4s %2d-%2d m  %s' % (arm, lo, hi, '  '.join('%.2f' % x for x in q[:, 1:].mean(0))))
    seeds = [s for s in (666, 667) if ('P', s) in rows and ('L', s) in rows]; both = lambda f: ' / '.join('%.2f' % f(s) for s in seeds)  # noqa: E731
    for thr in (0.7, 0.5):
        for m in ('none', 'ada'):
            print('\n# IoU %.1f, statistics %s, seeds %s\n| arm | P | L | cost L - P | P - P(TT) |\n|---|---|---|---|---|' % (thr, m, seeds))
            for arm in ['saved'] + list(ARMS):
                if seeds and ('P', seeds[0], m, arm, thr) in ap:
                    g = lambda r, s, x=arm: ap[r, s, m, x, thr]  # noqa: E731
                    print('| %s | %s | %s | %s | %s |' % (arm, both(lambda s: g('P', s)), both(lambda s: g('L', s)), both(lambda s: g('L', s) - g('P', s)), both(lambda s: g('P', s) - g('P', s, 'TT'))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['run', 'read']); p.add_argument('--out', type=Path, default=Path('/storage/item184')); p.add_argument('--row', choices=['P', 'L'], default='P')
    p.add_argument('--seed', type=int, default=666); p.add_argument('--stride', type=int, default=4); p.add_argument('--stats', type=int, default=1000); p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--limit', type=int, default=None); a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis')); {'run': run, 'read': read}[a.mode](a)
