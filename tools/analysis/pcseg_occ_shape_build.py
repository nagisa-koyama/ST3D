"""Build the shape-only occupancy teacher (pcseg/multitask/occ_shape.py; experiments_md 20261211_03) for whole sequences.
CPU only, as a Slurm job:

  NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK python3 analysis/pcseg_occ_shape_build.py --out <dir> --seqs 015 016 ...

Writes <out>/<seq>/<frame>.npz (state: uint8 752 x 752 x 30), <out>/<seq>/stats.json (last, so its presence means the
sequence is complete) and <out>/manifest.json, which every later call must match."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pcocc.build import MOVER_SHELL, RANGE_CUT                                                          # noqa: E402
from pcocc.scans import CENSUS_SHA256, PANDAR64, SENSOR_MODELS_SHA256, sensor_origins, stale_frames     # noqa: E402
from pcseg.multitask import occ_shape as S                                                              # noqa: E402
from pcseg.pandaset_seg import N_FRAMES                                                                 # noqa: E402

ROOT = '/home/koyama/data/pandaset/dataset'


def git(*a):
    return subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True).stdout.strip()


def manifest():
    return {'teacher': 'shape only: occupied / free / unknown', 'device': PANDAR64, 'grid': S.GRID.to_dict(),
            'shift_z': S.SHIFT_Z, 'codes': {'unknown': S.UNKNOWN, 'free': S.FREE, 'free_near': S.FREE_NEAR,
                                            'occupied': S.OCCUPIED},
            'range_cut_m': list(RANGE_CUT), 'mover_shell_m': MOVER_SHELL, 'shell_floor_m': S.SHELL_FLOOR,
            'reads': ['lidar clouds of the device', 'lidar poses and times', 'cuboids of the device'],
            'sensor_models_sha256': SENSOR_MODELS_SHA256, 'census_sha256': CENSUS_SHA256,
            'design': 'experiments_md episodes/20261211_03'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--seqs', nargs='+', required=True)
    p.add_argument('--frames', nargs='*', type=int, default=None, help='output frames (default: all)')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m, path = manifest(), out / 'manifest.json'
    try:
        with open(path, 'x') as f:
            json.dump(m, f, indent=1)
    except FileExistsError:
        time.sleep(2)                                                   # another job may be writing it
        if json.loads(path.read_text()) != json.loads(json.dumps(m)):
            raise SystemExit('%s was built with other settings' % path)
    dirty = git('status', '--porcelain', '--', 'pcocc', 'pcseg', 'tools/analysis/pcseg_occ_shape_build.py').splitlines()
    origin, stale = sensor_origins()[PANDAR64], stale_frames()
    for seq in a.seqs:
        d = out / seq
        if (d / 'stats.json').exists():
            print(seq, 'is complete, skipped', flush=True)
            continue
        d.mkdir(exist_ok=True)
        t0 = time.time()
        sh = S.SequenceShape(ROOT, seq, PANDAR64, origin, stale)
        load, counts, size = time.time() - t0, {}, 0
        for t in range(N_FRAMES) if a.frames is None else a.frames:
            state = sh.frame(t)
            f = d / ('%02d.npz' % t)
            np.savez_compressed(f, state=state)
            counts[t] = np.bincount(state.reshape(-1), minlength=4).tolist()
            size += f.stat().st_size
        st = dict(sh.stats, seq=seq, load_s=round(load, 1), total_s=round(time.time() - t0, 1), bytes=size,
                  counts=counts, git=git('rev-parse', 'HEAD'), dirty=dirty, slurm_job=os.environ.get('SLURM_JOB_ID'))
        (d / 'stats.json').write_text(json.dumps(st))
        c = np.array(list(counts.values()))
        print('%s: load %.0f s, %.1f s per frame, %.2f MB per frame; occupied %.0f k, free near %.0f k, free %.0f k, '
              'unknown %.0f %%; movers %d' % (seq, load, (st['total_s'] - load) / len(c), size / len(c) / 1e6,
                                              *(c[:, k].mean() / 1e3 for k in (3, 2, 1)),
                                              100 * c[:, 0].mean() / c[0].sum(), st['movers']), flush=True)
    print('pcseg_occ_shape_build finished', flush=True)


if __name__ == '__main__':
    main()
