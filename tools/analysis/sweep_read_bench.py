"""Cold NFS read time of one accumulated nuScenes sample's files, read one after another (as get_lidar_with_sweeps does)
against a thread pool (experiments_md 20261003_14; user 2026-12-05 「プロファイリングして高速化すれば実験効率があがる」).
loader_profile.py (38440) found np.fromfile to be ~85% of an accumulated nuScenes sample (10-17 files, 0.06-0.12 s
each, cold over NFS). np.fromfile releases the GIL while it reads, so threads can overlap the per-file latency.

    python analysis/sweep_read_bench.py <cfg> <block> <n_anchors_per_arm> <threads,threads,...>

Each variant reads its OWN anchors (strided far apart, so no file is shared between variants and every read is cold): the
anchor file plus its first MAX_SWEEPS - 1 stored sweeps. Variant 0 reads sequentially; the others with a pool of that many
threads. Prints seconds per sample per variant and checks that every variant returns the same bytes as a sequential re-read.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, '.')
import _init_path  # noqa: F401,E402
from loader_profile import build  # noqa: E402  (this script's own directory is sys.path[0])


def files_of(ds, i, max_sweeps):
    info = ds.infos[i]
    return [str(ds.root_path / info['lidar_path'])] + \
        [str(ds.root_path / s['lidar_path']) for s in info['sweeps'][:max_sweeps - 1]]


def read(path):
    return np.fromfile(path, dtype=np.float32, count=-1)


def main(cfg_path, block, n, threads):
    ds, _ = build(cfg_path, block)
    dc = ds.dataset_cfg
    max_sweeps = dc.get('MAX_SWEEPS', 1)
    variants = [0] + threads
    total = len(ds.infos)
    step = total // (n * len(variants) + 1)
    idx = list(range(step // 2, total, step))[:n * len(variants)]
    print('%s [%s]: MAX_SWEEPS %d, %d anchors per variant, stride %d' % (cfg_path, block, max_sweeps, n, step))
    for a, t in enumerate(variants):
        mine = idx[a::len(variants)]
        nfiles, nbytes, t0 = 0, 0, time.time()
        pool = ThreadPoolExecutor(max_workers=t) if t else None
        outs = []
        for i in mine:
            fs = files_of(ds, i, max_sweeps)
            arrs = list(pool.map(read, fs)) if pool else [read(f) for f in fs]
            nfiles += len(fs)
            nbytes += sum(x.nbytes for x in arrs)
            outs.append((fs, arrs))
        dt = time.time() - t0
        if pool:
            pool.shutdown()
        same = all(np.array_equal(x, read(f)) for fs, arrs in outs for f, x in zip(fs, arrs))
        print('  %-11s %.3f s per sample, %.1f files per sample, %.1f MB/s, %.1f ms per file; bytes equal: %s'
              % ('sequential' if not t else '%d threads' % t, dt / len(mine), nfiles / len(mine),
                 nbytes / dt / 1e6, 1e3 * dt / nfiles, same))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(',')])
