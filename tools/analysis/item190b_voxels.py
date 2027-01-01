"""Item 190b, beside the reading (experiments_md 20261003_05 §5), ANALYSIS, CPU: occupied voxels per labelled vehicle in the arms of item190b_faces.py.

The arms hold equal point numbers, but not equal numbers of occupied voxels, and CenterPoint averages the points of a voxel.

    python analysis/item190b_voxels.py [frames]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import analysis.item190b_faces as F  # noqa: E402

M, A, B = F.M, F.A, F.B
SIZE, C = np.array([0.1, 0.1, 0.15]), None


def one_frame(i):
    info = C.ds.infos[i]; one, acc, _, g, pick, fill, boxes = C.split(info); ego = B.frame_truth(C, i)[3]; out = []; vox = lambda p: len(np.unique(np.floor((p[:, :3] + 200.0) / SIZE).astype(int), axis=0))          # noqa: E731
    for j, b in enumerate(boxes):
        s = one[A.in_box(one, b, 0.0)[0]]
        if len(s) < 5 or info['annos']['name'][j] != 'Vehicle':
            continue
        arms = [s] + [(lambda p: p[A.in_box(p, b, 0.0)[0]])(np.concatenate([one[fill], acc[k[g[k] == j]]])) for k in pick.values()]; out.append([ego, np.hypot(*b[:2])] + [len(p) for p in arms] + [vox(p) for p in arms])
    return out


if __name__ == '__main__':
    from pcdet.utils import common_utils
    M.Clouds = F.Clouds; C = M.make(common_utils.create_logger(None, rank=0), 666, None); n = int(sys.argv[1]) if len(sys.argv) > 1 else 40; pick = list(range(13, len(C.ds), len(C.ds) // n))[:n]
    with Pool(8) as pool:
        r = np.array([v for f in pool.map(one_frame, pick, chunksize=1) for v in f])
    print('%d frames, %d vehicles with 5 or more recorded points; points, occupied voxels (S / on / any / all)' % (n, len(r)))
    for name, e in (('all frames', r[:, 0] >= 0), ('sensor < 1 m', r[:, 0] < 1), ('sensor >= 5 m', r[:, 0] >= 5)):
        for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 80)):
            x = r[e & (r[:, 1] >= lo) & (r[:, 1] < hi)]; print('| %s | %d-%d m | %d | %s | %s |' % (name, lo, hi, len(x), ' / '.join('%.0f' % v for v in x[:, 2:6].mean(0)), ' / '.join('%.1f' % v for v in x[:, 6:].mean(0))))
