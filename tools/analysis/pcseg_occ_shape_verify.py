"""After pcseg_occ_shape_build.py: is the teacher complete, does it sit on its augmented clouds, and what does it cost
the loader? (experiments_md 20261211_03 §3, §4). CPU.

  python3 analysis/pcseg_occ_shape_verify.py --teacher /home/koyama/data/pcseg/occ_shape_p64/v1 --out <json>"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / 'tests', REPO, REPO / 'tools'):
    sys.path.insert(0, str(p))
import _init_path                                                    # noqa: F401,E402
from test_pcseg_mtl_data import _cfg, _dataset                       # noqa: E402
from pcseg.multitask.engine import target_dump                       # noqa: E402
from pcseg.multitask.occ_shape import GRID, read_state               # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--frames', type=int, default=24)
    a = p.parse_args()
    root, out = Path(a.teacher), {}
    plain, cfg = _dataset(_cfg('det-xyz')), _cfg('occ-xyz')
    cfg.DATA_CONFIG.OCC.ROOT = a.teacher
    taught = _dataset(cfg)
    counts, short, git = [], [], set()
    for s in sorted({i['sequence'] for i in plain.pandaset_infos}):
        f = root / s / 'stats.json'
        st = json.loads(f.read_text()) if f.exists() else {'counts': {}}
        if len(st['counts']) != 80 or len(list((root / s).glob('*.npz'))) != 80:
            short.append(s)
        counts += list(st['counts'].values())
        git.add((st.get('git'), len(st.get('dirty', []))))
    c = np.array(counts, dtype=float)
    out.update(sequences_incomplete=short, frames=len(c), git=sorted(map(str, git)),
               mean_voxels=dict(zip(('unknown', 'free', 'free_near', 'occupied'), c.mean(0).round().tolist())),
               fewest_occupied=int(c[:, 3].min()), fewest_free_near=int(c[:, 2].min()), fewest_free=int(c[:, 1].min()))
    assert read_state(root, '015', 40).shape == GRID.shape
    idx = [k for k, i in enumerate(taught.pandaset_infos) if i['sequence'] in taught.teacher.sequences]
    idx = [idx[j] for j in np.linspace(0, len(idx) - 1, a.frames).round().astype(int)]
    for name, ds in (('plain', plain), ('taught', taught)) * 2:               # the second round has both warm
        t0 = time.time()
        for i in idx:
            np.random.seed(i)
            ds[i]
        out['loader_s_per_frame_' + name] = (time.time() - t0) / len(idx)
    rows = [r for r in target_dump(taught, n_frames=a.frames) if r['occ']['occupied']]
    for k in ('free_near_touching_a_point', 'occupied_seen_by_this_scan'):
        v = [r['occ'][k] for r in rows]
        out[k] = {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v))}
    out['occupied_targets_inside_boxes'] = {n: float(np.mean([r['occ']['occupied_inside_boxes'].get(n, 0) for r in rows]))
                                            for n in taught.class_names}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if short or out['free_near_touching_a_point']['max'] > 0.01:
        raise SystemExit('the teacher is incomplete or does not sit on its clouds')


if __name__ == '__main__':
    main()
