"""Pre-launch checks of item 194c, whole beams drawn at random on Lyft -> nuScenes (experiments_md 20261003_05 §5). CPU, Lyft TRAIN, source labels only.

    python analysis/item194_lyft_rows_check.py <old lyft_rings.py> <frames> <draws> <out.json>

Per platform: A. the scan-pattern row's mask equals the old module's at the same random state, 40 frames; B. kept beams per draw, gaps, points; C. beams and points on each Car
training box by distance, and the share of cars left without a point, both arms on the same boxes.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from item194_random_rows_check import DIST, load_cfg  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets.lyft import lyft_ring_pattern as RP  # noqa: E402
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402

CFG = 'cfgs/da-ieee-access-analysis/item194/centerpoint-item194-l2n-randomrows.yaml'


def main(old_path, n, draws, out):
    spec = importlib.util.spec_from_file_location('old_lyft_rings', old_path); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    c, res, good = load_cfg(CFG), {}, True
    for block in ('LYFT_40BEAM', 'LYFT_64BEAM'):
        ds, _, _ = build_dataloader(dataset_cfg=c.DATA_CONFIGS[block], class_names=c.CLASS_NAMES, batch_size=1, dist=False, workers=0, logger=common_utils.create_logger(), training=True, model_ontology=c.get('ONTOLOGY'))
        rnd = ds.ring_pattern_cfg; assert rnd.ROW_DRAW == 'random'; lat = {k: v for k, v in rnd.items() if k != 'ROW_DRAW'}; rng = np.random.default_rng(194)
        s = {a: dict(beams=[], gaps=[], points=[], cars=[]) for a in ('lattice', 'random')}; idx = list(range(0, len(ds.infos), max(1, len(ds.infos) // n)))[:n]; same = 0
        for j, i in enumerate(idx):
            info = ds.infos[i]; stem = Path(info['lidar_path']).stem; p = ds.get_lidar_with_sweeps(i, max_sweeps=ds.dataset_cfg.MAX_SWEEPS); e = ds._ring_cache[stem]; ring, lev = RP.ring_ids(e['counts']), np.asarray(e['lev'], float)
            if j < 40:
                d = np.random.RandomState(j); pv, ph = d.random_sample(), d.random_sample(); a = RP.ring_pattern_keep(stem, p, e, lat, rng=np.random.RandomState(j))
                same += int(np.array_equal(a, old.ring_pattern_mask(p[:, :3], ring, lev, 1.33, 0.332, pv, ph, rnd.get('TARGET_FOV_DEG', None))[0]))
            box = np.asarray(info['gt_boxes'])[np.asarray(info['gt_names']) == 'car'][:, :7].astype(np.float32); inside = roiaware_pool3d_utils.points_in_boxes_cpu(p[:, :3].astype(np.float32), box) > 0 if len(box) else np.zeros((0, len(p)), bool)
            box, inside = box[inside.sum(1) > 0], inside[inside.sum(1) > 0]
            for _ in range(draws):
                for arm, cfg in (('lattice', lat), ('random', rnd)):
                    k = RP.ring_pattern_keep(stem, p, e, cfg, rng=rng); r = np.unique(ring[k]); s[arm]['beams'].append(len(r)); s[arm]['gaps'] += np.abs(np.diff(np.sort(lev[r]))).tolist(); s[arm]['points'].append(int(k.sum()))
                    s[arm]['cars'] += [(float(np.hypot(*b[:2])), len(np.unique(ring[m & k])), int((m & k).sum())) for b, m in zip(box, inside)]
        assert all(len(v['cars']) for v in s.values()), 'no car found: check the class name'
        t = {}
        for a, v in s.items():
            g, x = np.array(v['gaps']), np.array(v['cars']); t[a] = dict(beams=float(np.mean(v['beams'])), gap=[float(q) for q in np.percentile(g, [50, 10, 90])], points=float(np.mean(v['points'])), cars={})
            for lo, hi in DIST + [(0, 75)]:
                y = x[(x[:, 0] >= lo) & (x[:, 0] < hi)]; t[a]['cars']['%d-%d' % (lo, hi)] = [len(y)] + ([float(y[:, 1].mean()), float(y[:, 2].mean()), float((y[:, 2] == 0).mean())] if len(y) else [0.0] * 3)
        ratio = t['random']['points'] / t['lattice']['points']; ok = same == min(40, len(idx)) and 0.97 <= ratio <= 1.03; good &= ok; res[block] = dict(t, same=same, frames=len(idx))
        print('\n%s, %d frames: identity %d; points per frame random / lattice %.0f / %.0f = %.3f -> %s' % (block, len(idx), same, t['random']['points'], t['lattice']['points'], ratio, 'PASSED' if ok else 'FAILED'))
        print('   beams per sample %.2f / %.2f; gaps, median (10 to 90 %%): %.2f (%.2f to %.2f) / %.2f (%.2f to %.2f)' % ((t['random']['beams'], t['lattice']['beams']) + tuple(t['random']['gap']) + tuple(t['lattice']['gap'])))
        for k in t['lattice']['cars']:
            print('   cars at %6s m, n %6d: beams %5.2f / %5.2f, points %6.1f / %6.1f, without a point %.3f / %.3f' % ((k, t['lattice']['cars'][k][0]) + tuple(z for q in (1, 2, 3) for z in (t['random']['cars'][k][q], t['lattice']['cars'][k][q]))))
    json.dump(res, open(out, 'w'), indent=1); print('ITEM 194c ROWS', 'CHECKS PASSED' if good else 'FAILED'); return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
