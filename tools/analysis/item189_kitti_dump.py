"""Target dump of item 189's KITTI row (experiments_md 20261003_05 §5; bug_prevention_checklist rules 1, 4, 8): the training loader with augmentation off beside the cropped oracle's on
the same frames. Checked: points identical; boxes and labels = the oracle's plus the vans of 2.75 to 5.55 m as Car, in the recorded order, on frames with and without a dropped box before a
class box; an empty interval repeats the oracle; every renamed van gets a Car peak; evaluation identical. ANALYSIS, CPU.

    python analysis/item189_kitti_dump.py [frames]
"""
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import analysis.factorswap_s2_target_dump as D  # noqa: E402

A = 'cfgs/da-ieee-access-analysis/'
BASE, ROW = A + 'item133/centerpoint-item133-f-kitti-fovcrop-o.yaml', A + 'item189/centerpoint-item189-kitti-fovcrop-classdef.yaml'


def main(n):
    (bcfg, b), (cfg, s), (ecfg, e) = [D.build(p, True) for p in (BASE, ROW, ROW)]
    sub = cfg.DATA_CONFIG.TRAIN_FACTOR_SWAP.GT_RENAME_BY_LENGTH; lo, hi = sub.MIN, sub.MAX
    e.dataset_cfg.TRAIN_FACTOR_SWAP.GT_RENAME_BY_LENGTH.update(MIN=1e8, MAX=1e9)
    assert s.dataset_cfg.TRAIN_FACTOR_SWAP.GT_RENAME_BY_LENGTH.MIN == lo
    names = np.concatenate([i['annos']['name'] for i in b.kitti_infos]); length = np.concatenate([i['annos']['dimensions'][:, 0] for i in b.kitti_infos]); van = names == 'Van'; take = van & (length >= lo) & (length < hi)
    print('TRAIN: %d frames, %d Car, %d Van, of these %d from %.2f to %.2f m (%.1f %%); Car boxes +%.1f %%' % (len(b.kitti_infos), (names == 'Car').sum(), van.sum(), take.sum(), lo, hi, 100 * take.sum() / van.sum(), 100 * take.sum() / (names == 'Car').sum()))
    idx = np.unique(np.linspace(0, len(b) - 1, n).astype(int)); same = ident = added = order = emptied = 0; with_van, pairs = [], []
    for i in idx:
        x, y, z = D.item(b, i), D.item(s, i), D.item(e, i); an = b.kitti_infos[i]['annos']; raw = an['name'][an['name'] != 'DontCare']; dims = an['dimensions'][an['name'] != 'DontCare']
        want = ((raw == 'Van') & (dims[:, 0] >= lo) & (dims[:, 0] < hi)).sum(); dropped = np.isin(raw, list(cfg.CLASS_NAMES), invert=True); cls = np.flatnonzero(~dropped); order += bool(dropped.any() and len(cls) and np.flatnonzero(dropped)[0] < cls[-1])
        ident += bool(np.array_equal(x['points'], z['points']) and np.array_equal(x['gt_boxes'], z['gt_boxes']))
        old = np.array([(x['gt_boxes'] == g).all(1).any() if len(x['gt_boxes']) else False for g in y['gt_boxes']], bool); new = y['gt_boxes'][~old]
        ok = np.array_equal(x['points'], y['points']) and np.array_equal(y['gt_boxes'][old], x['gt_boxes']) and (new[:, 7] == 1).all() and ((new[:, 3] >= lo - 1e-4) & (new[:, 3] < hi)).all() and len(new) <= want
        same += bool(ok); added += len(new); emptied += want - len(new)
        if len(new) and len(pairs) < 24: pairs.append((x, y)); with_van.append(len(new))
    print('%d strided frames, %d with a dropped box before a class box: empty interval == oracle on %d; oracle plus vans as Car on %d; %d vans added, %d left out (no point in the crop or out of the range)' % (len(idx), order, ident, same, added, emptied))
    assert ident == same == len(idx) and added > 0 and order > 0
    t0, t1 = D.targets(bcfg, b, [x for x, _ in pairs]), D.targets(cfg, s, [y for _, y in pairs]); print('targets of %d frames with vans: oracle boxes %s peaks %s; row boxes %s peaks %s; ignore labels %d / %d' % (len(pairs), t0[0], t0[1], t1[0], t1[1], t0[2], t1[2]))
    assert t1[0]['Car'] - t0[0]['Car'] == sum(with_van) and 0 < t1[1]['Car'] - t0[1]['Car'] <= sum(with_van) and t1[2] == t0[2] and all(t0[k][c] == t1[k][c] for k in (0, 1) for c in ('Pedestrian', 'Cyclist'))
    (_, b), (_, s) = [D.build(p, False) for p in (BASE, ROW)]
    for i in (0, 500, 1500):
        x, y = D.item(b, i), D.item(s, i); assert np.array_equal(x['points'], y['points']) and np.array_equal(x.get('gt_boxes', 0), y.get('gt_boxes', 0))
    print('evaluation mode identical on 3 frames\nALL PASSED')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
