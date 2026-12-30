"""Check a row that redraws its thinning at every load (DATA.FACTOR_SWAP.REDRAW; experiments_md episodes/20261227_02 §10;
bug_prevention_checklist rules 4 and 8). CPU only. Prints no score.

  R  rule      ds.load(i, draw) equals the recorded frame thinned by the documented rule, written without pcseg.factor_ops
               (pcseg_arm_smoke_check.ring_draw / density_draw), labels included, on --frames frames with a new draw each;
  W  workers   through a DataLoader as train_seg builds it, two epochs: every sample is the one its recorded draw gives in the
               main process, no frame gets the same draw twice, and no draw number occurs twice;
  S  seen      the points per load against the fixed row's, and the share of a frame's recorded points met in 1, 10, 100 loads;
  D  dump      with --dump (a run's target_dump.json): the train rows are reproduced from the draw they recorded, and the val
               rows are those of the config without the block.

    python3 analysis/pcseg_redraw_check.py --cfg cfgs/pcseg/spunet-p1-n1r-nuslat-redraw-xyz.yaml --out <dir>/n1r.json [--dump ..]

Run from <worktree>/tools. Exit status 1 if any check fails.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../..'))


class Recording:
    """The training set as a DataLoader worker reads it, each sample with its index and the draw it used."""

    def __init__(self, ds, idxs):
        self.ds, self.idxs, self.last = ds, list(idxs), None
        load = ds.load                      # every sample reads its frame through load()

        def record(index, *draw):
            self.last = draw[0] if draw else None
            return load(index, *draw)
        ds.load = record

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        s = self.ds[self.idxs[k]]
        return self.idxs[k], self.last, s


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in ('grid_coord', 'feat', 'segment')) and a['frame_key'] == b['frame_key']


def _list(batch):
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dump')
    ap.add_argument('--frames', type=int, default=44)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    import torch
    import train_seg
    from analysis import pcseg_arm_smoke_check as ck
    from pcseg import engine
    from pcseg.class_map import build_class_map
    from pcseg.pandaset_seg import read_frame

    cfg = train_seg.load_cfg(args.cfg)
    spec = cfg.DATA.FACTOR_SWAP
    if spec.get('REDRAW', None) is not True or cfg.DATA.get('EVAL_PERTURB', None) is not None:
        raise ValueError('%s is not a REDRAW row' % args.cfg)
    fixed_cfg = copy.deepcopy(cfg)
    fixed_cfg.DATA.FACTOR_SWAP.pop('REDRAW')
    sets, fixed = train_seg.build_datasets(cfg), train_seg.build_datasets(fixed_cfg)['train']
    ds = sets['train']
    idxs = np.unique(np.linspace(0, len(ds) - 1, num=args.frames).round().astype(int)).tolist()
    rates = json.load(open(spec.DENSITY.RATES)) if spec.get('DENSITY', None) is not None else None
    rng = np.random.default_rng(20261230)
    res = {'cfg': args.cfg, 'frames': len(idxs), 'checks': {}}

    errs, diffs, n_new, n_fixed, seen = [], [], [], [], {1: [], 10: [], 100: []}
    for k, i in enumerate(idxs):
        seq, frame = ds.frames[i]
        pts, raw, _ = read_frame(ds.root, seq, frame, ds.device, ds.pose(seq, frame))
        draw = int(rng.integers(0, 2 ** 31 - 1))
        got = ds.load(i, draw)
        bad, diff = ck.check_ring(got, pts, ds.class_map(raw), ds.shift, spec.RING, rates, got[3], tag='/draw%d' % draw)
        errs += bad
        diffs.append(diff)
        n_new.append(len(got[0]))
        n_fixed.append(len(fixed.load(i)[0]))
        if k % 11 == 0:                                                            # four frames, 100 loads each
            met = np.zeros(len(pts), dtype=bool)
            coord = pts[:, :3] + ds.shift
            for n in range(1, 101):
                met[ds.factor_ops(coord, pts[:, 3], got[3], int(rng.integers(0, 2 ** 31 - 1)))[0]] = True
                if n in seen:
                    seen[n].append(float(met.mean()))
    res['checks']['R_rule'] = errs
    res['points_per_load'] = {'redraw': float(np.mean(n_new)), 'fixed': float(np.mean(n_fixed)), 'ratio': float(np.mean(n_new) / np.mean(n_fixed))}
    res['max_share_differing_from_the_rule'] = float(max(diffs))
    res['share_of_recorded_points_met'] = {str(k): float(np.mean(v)) for k, v in seen.items()}
    if abs(res['points_per_load']['ratio'] - 1) > 0.05:
        res['checks']['S_points_per_load'] = ['%.3f times the fixed row' % res['points_per_load']['ratio']]

    torch.manual_seed(666); np.random.seed(666)
    loader = torch.utils.data.DataLoader(Recording(ds, idxs), batch_size=4, shuffle=True, num_workers=args.workers, collate_fn=_list)
    ep = [[x for b in loader for x in b] for _ in range(2)]
    del ds.load                                                                    # the recording wrapper
    errs = []
    if any(d is None for e in ep for _, d, _ in e):
        errs.append('a sample without a draw')
    else:
        draws = [d for e in ep for _, d, _ in e]
        if len(set(draws)) != len(draws):
            errs.append('%d draw numbers occur twice' % (len(draws) - len(set(draws))))
        first = {i: s for i, _, s in ep[0]}
        errs += ['%s: the same sample in both epochs' % s['frame_key'] for i, _, s in ep[1] if same(s, first[i])]
        errs += ['%s: the worker\'s sample is not its draw\'s' % s['frame_key'] for e in ep for i, d, s in e if not same(s, ds.sample(i, d))]
    res['checks']['W_workers'] = errs

    if args.dump:
        names = build_class_map(cfg.DATA.CLASS_MAP).names
        job = json.load(open(args.dump))
        errs = []
        for r in job['train']:
            i = [('%s/%02d' % f) for f in ds.frames].index(r['frame'])
            seg = ds.load(i, int(r['draw']))[2]
            if r['points'] != len(seg) or r['point_counts'] != ck.counts(seg, names):
                errs.append('train %s: the job\'s counts are not its draw\'s' % r['frame'])
        base = engine.target_dump({'val': train_seg.build_datasets(ck.strip_blocks(cfg))['val']}, names)
        errs += ck.dump_diff({'val': job['val']}, base)
        res['checks']['D_dump'] = errs
    res['pass'] = all(not v for v in res['checks'].values())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'checks'}, indent=1))
    for k, v in res['checks'].items():
        print('%s: %s' % (k, 'ok' if not v else '%d problems, first: %s' % (len(v), v[0])))
    sys.exit(0 if res['pass'] else 1)


if __name__ == '__main__':
    main()
