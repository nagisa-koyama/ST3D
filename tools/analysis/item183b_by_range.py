"""Item 183, beside its reading: the AP that the firings add (R - B1) split over the cars' distance, from the stored features. ANALYSIS, CPU.

    python3 analysis/item183b_by_range.py /home/koyama/data/item183
"""
import pickle
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'analysis')); sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))


def main():
    import _init_path  # noqa: F401
    import item182_waymo_gap_by_car as I
    import item183_ray_evidence as M
    import waymo_target_residual as W
    z = np.load('/home/koyama/data/item182/gt.npz', allow_pickle=True); gt = z['gt'].item(); fids = list(gt)[::4]; keep = set(fids); feat = pickle.load(open(Path(sys.argv[1]) / 'features.pkl', 'rb'))
    assert set(feat) == keep
    seg = {s: i % 2 for i, s in enumerate(sorted({f[:-4] for f in fids}))}; off = np.cumsum([0] + [len(gt[f]) for f in fids]); r = np.concatenate([np.linalg.norm(gt[f][:, :2], axis=1) for f in fids])
    cuts = [('0-20', r < 20), ('20-35', (r >= 20) & (r < 35)), ('35-50', (r >= 35) & (r < 50)), ('50+', r >= 50)]
    print('| detector | seed | re-scoring | all | %s |\n|%s' % (' | '.join('%s m (%.0f %%)' % (k, 100 * m.mean()) for k, m in cuts), '---|' * 8))
    for n, s in (('ACC', 666), ('ACC', 667), ('ST', 666), ('ST', 667)):
        d = {x['frame_id']: x for x in pickle.load(open(TOOLS.parent / 'output' / I.ROWS[n][s], 'rb')) if x['frame_id'] in keep}
        box = {f: d[f]['boxes_lidar'][d[f]['name'] == 'Car'].astype(np.float32) for f in fids}; c = np.cumsum([0] + [len(box[f]) for f in fids]); X = np.concatenate([feat[f][n, s] for f in fids])
        assert len(X) == c[-1]; half = np.concatenate([np.full(len(box[f]), seg[f[:-4]]) for f in fids]); cred = {}

        def credit(p):
            own = np.concatenate([np.where(m >= 0, off[i] + m, -1) for i, f in enumerate(fids) for m in [W.greedy_match(gt[f], box[f], p[c[i]:c[i + 1]], 0.7)[0]]]); out = np.zeros(off[-1])
            q = I.interpolated_credit(p, own >= 0, off[-1]); out[own[own >= 0]] = q[own >= 0]; return out, own >= 0
        cred['raw'], y = credit(X[:, 0])
        for k in ('B1', 'R'):
            cred[k], _ = credit(M.rescore(X, y, half, M.SETS[k]))
        for k, g in (('B1 - raw', cred['B1'] - cred['raw']), ('R - B1', cred['R'] - cred['B1'])):
            print('| %s | %d | %s | %+.2f | %s |' % (n, s, k, 100 * g.mean(), ' | '.join('%+.2f' % (100 * g[m].sum() / len(g)) for _, m in cuts)), flush=True)


if __name__ == '__main__':
    main()
