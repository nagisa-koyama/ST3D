"""Item 145 checks c1 and c2 (experiments_md 20261003_05 §5 item 145), CPU, in the container, before any GPU scoring.

    python3 analysis/item145_checks.py OUT_JSON [T ...]          T in W L64 K L40 P64 PGT (default all)

c1, per target, on the resolved scoring configs of its rows (analysis/item145_read.py's CFG):
  - every row's evaluation block (DATA_CONFIG_TAR, else DATA_CONFIG) is the same block (equal as resolved JSON);
  - its DATASET, LIDAR_CONFIG / LIDAR_DEVICE and val split are the target's; MAX_SWEEPS at most 1;
  - its processors are exactly mask_points_and_boxes_outside_range, sample_points, shuffle_points (shuffle off at test),
    and it holds no perturbing key (factor swap, ring pattern, histogram or density calibration, re-render, cone crop);
  - beside: whether the MODEL blocks are equal across rows.
c2, per target: the test-time draw with adabn_eval.fix_eval_draw is fixed. The val loader (workers 0, batch 1) gives the
  first 40 frames after fix_eval_draw(1024) (A); a statistics pass over 4 TRAIN frames (adabn_utils.train_split_stats_loader,
  workers 0) and a torch draw follow; fix_eval_draw(1024) again gives B. PASS if A and B are equal array for array. Beside
  (teeth): the same 40 frames drawn after a statistics pass without the reseed differ from A on k frames. Also the TRAIN
  split's frame count N (the `target` scorings must read "1000 of N"), and on PandarGT the share of drawn val and TRAIN
  points outside the 60-deg cone (its clouds are expected to lie in it).
Writes OUT_JSON ({T: {c1, c2, n_train, ...}}); exit 0 only if every target passes both.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS / 'analysis'))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from easydict import EasyDict  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pcdet.config import cfg_from_yaml_file  # noqa: E402
from pcdet.utils import adabn_utils, common_utils  # noqa: E402
import adabn_eval as AE  # noqa: E402
import item145_read as R  # noqa: E402

FRAMES, STATS_FRAMES = 40, 4
EXPECT = {'W': ('WaymoDataset', None), 'K': ('KittiDataset', None), 'L40': ('LyftDataset', 40),
          'L64': ('LyftDataset', 64), 'P64': ('PandasetDataset', 0), 'PGT': ('PandasetDataset', 1)}
PROCESSORS = ['mask_points_and_boxes_outside_range', 'sample_points', 'shuffle_points']
PERTURBING = ('SWAP', 'RING', 'HIST', 'DENSITY', 'CONE_CROP', 'THIN', 'LATTICE', 'CALIB', 'RERENDER', 'FACTOR')


def load(path):
    c = EasyDict()
    cfg_from_yaml_file(str(TOOLS / path), c)
    return c


def eval_block(c):
    return c.DATA_CONFIG_TAR if c.get('DATA_CONFIG_TAR', None) else c.DATA_CONFIG


def digest(x):
    return hashlib.md5(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def c1(t):
    cfgs = {r: R.CFG[(t, r)] for r in R.ROWS[t]}
    loaded = {r: load(p) for r, p in cfgs.items()}
    blocks = {r: eval_block(c) for r, c in loaded.items()}
    bad = []
    if len({digest(b) for b in blocks.values()}) != 1:
        bad.append('evaluation blocks differ across rows: %s' % {r: digest(b)[:8] for r, b in blocks.items()})
    b = blocks[R.ROWS[t][0]]
    ds, lidar = EXPECT[t]
    got_lidar = b.get('LIDAR_CONFIG', b.get('LIDAR_DEVICE', None))
    if b.DATASET != ds or (lidar is not None and got_lidar != lidar):
        bad.append('dataset %s lidar %s, want %s %s' % (b.DATASET, got_lidar, ds, lidar))
    if b.DATA_SPLIT['test'] != 'val':
        bad.append('test split %s' % b.DATA_SPLIT['test'])
    if (b.get('MAX_SWEEPS', 1) or 1) > 1:
        bad.append('MAX_SWEEPS %s' % b.MAX_SWEEPS)
    names = [p.NAME for p in b.DATA_PROCESSOR]
    if names != PROCESSORS:
        bad.append('processors %s' % names)
    sh = [p for p in b.DATA_PROCESSOR if p.NAME == 'shuffle_points']
    if sh and sh[0].SHUFFLE_ENABLED.get('test', False):
        bad.append('shuffle on at test')
    pert = [k for k in b.keys() if any(s in k.upper() for s in PERTURBING)]
    pert += ['%s.%s' % (p.NAME, k) for p in b.DATA_PROCESSOR for k in p.keys() if any(s in k.upper() for s in PERTURBING)]
    if pert:
        bad.append('perturbing keys %s' % pert)
    budget = [p.NUM_POINTS for p in b.DATA_PROCESSOR if p.NAME == 'sample_points']
    return dict(pass_=not bad, problems=bad, budget=budget[0] if budget else None,
                model_equal=len({digest(c.MODEL) for c in loaded.values()}) == 1, cfg=cfgs[R.ROWS[t][0]],
                fov=(b.get('EVAL_FOV_DEGREE', None), b.get('EVAL_FOV_HEADING', None))), loaded[R.ROWS[t][0]], b


def frames(loader, n):
    out = []
    for i, batch in enumerate(loader):
        if i >= n:
            break
        out.append(np.asarray(batch['points'])[:, 1:].copy())   # drop the batch index column
    return out


def c2(t, c, block):
    from pcdet.datasets import build_dataloader
    logger = common_utils.create_logger()
    ont = c.get('EVAL_ONTOLOGY', None) or c.get('ONTOLOGY', None)
    _, val, _ = build_dataloader(dataset_cfg=block, class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0,
                                 logger=logger, training=False, model_ontology=ont)

    def stats_pass():
        st = adabn_utils.train_split_stats_loader(block, c.CLASS_NAMES, ont, STATS_FRAMES, 1, 0, logger)
        pts = [np.asarray(b['points'])[:, 1:].copy() for b in st]
        torch.rand(10)
        return st, pts

    AE.fix_eval_draw(R.EVAL_SEED)
    a = frames(val, FRAMES)
    st, train_pts = stats_pass()
    AE.fix_eval_draw(R.EVAL_SEED)
    b = frames(val, FRAMES)
    same = len(a) == len(b) == FRAMES and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))
    stats_pass()
    cc = frames(val, FRAMES)
    teeth = sum(not (x.shape == y.shape and np.array_equal(x, y)) for x, y in zip(a, cc))
    out = dict(pass_=bool(same), frames=len(a), differ_without_reseed=int(teeth), n_train=len(st.dataset.dataset),
               n_val=len(val.dataset), points_per_frame=int(np.median([len(x) for x in a])))
    if t == 'PGT':
        from pcdet.datasets.pandaset.pandaset_dataset import cone_point_mask
        fov, heading = float(block.EVAL_FOV_DEGREE), float(block.get('EVAL_FOV_HEADING', 0.0))
        share = lambda arrs: float(np.mean(np.concatenate([~cone_point_mask(x, fov, heading) for x in arrs])))  # noqa: E731
        out.update(outside_cone_val=share(a), outside_cone_train=share(train_pts))
    return out


def main():
    out_json = Path(sys.argv[1])
    targets = sys.argv[2:] or R.ORDER
    res = json.load(open(out_json)) if out_json.exists() else {}
    ok = True
    for t in targets:
        r1, c, block = c1(t)
        r2 = c2(t, c, copy.deepcopy(block))
        res[t] = dict(c1=dict(r1, **{'pass': r1.pop('pass_')}), c2=dict(r2, **{'pass': r2.pop('pass_')}),
                      n_train=r2['n_train'])
        ok = ok and res[t]['c1']['pass'] and res[t]['c2']['pass']
        print('%s c1 %s %s | c2 %s: %d frames equal after the reseed; %d of %d differ without it; N train %d, val %d; '
              'median %d points per frame%s' % (t, 'PASS' if res[t]['c1']['pass'] else 'FAIL', r1['problems'] or '',
                                                 'PASS' if res[t]['c2']['pass'] else 'FAIL', r2['frames'],
                                                 r2['differ_without_reseed'], r2['frames'], r2['n_train'], r2['n_val'],
                                                 r2['points_per_frame'],
                                                 ('; outside the cone: val %.5f, train %.5f'
                                                  % (r2['outside_cone_val'], r2['outside_cone_train']))
                                                 if 'outside_cone_val' in r2 else ''), flush=True)
        json.dump(res, open(out_json, 'w'), indent=1, default=str)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
