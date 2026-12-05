"""Exact loader speed-ups and their one switch (experiments_md 20261205_02; user 2026-12-06: 既定で有効にする).

Each speed-up here returns the same arrays, bit for bit, in the same order and with the same random draws, as the code it
replaces. They are on by default; ST3D_LOADER_FAST=0 in the environment restores the original code paths (for an A/B
timing or if a doubt arises). Checked by tests/test_loader_fast.py (synthetic cases) and by
tools/analysis/loader_identity.py on real configs (every output array of a training sample, >= 40 frames).

- read_bins: a sample's point files read concurrently by a small thread pool. np.fromfile releases the GIL while it
  reads, so the per-file NFS latency (~0.1 s cold) overlaps; the arrays come back in the order asked.
- SORTED_SCALE_MIN_POINTS: augmentor_utils.scale_pre_object switches to sorted-candidate point-in-box tests at or above
  this many points (below it the one-time sort costs more than it saves).
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SWEEP_READ_THREADS = 8
SORTED_SCALE_MIN_POINTS = 50000

_pool = None
_pool_pid = None


def enabled():
    return os.environ.get('ST3D_LOADER_FAST', '1') != '0'


def _read(path, dtype):
    return np.fromfile(path, dtype=dtype, count=-1)


def read_bins(paths, dtype=np.float32):
    """[np.fromfile(p, dtype=dtype, count=-1) for p in paths], read concurrently. The pool is per process: a forked
    DataLoader worker creates its own, as a pool's threads do not survive a fork."""
    global _pool, _pool_pid
    paths = [str(p) for p in paths]
    if len(paths) <= 1 or not enabled():
        return [_read(p, dtype) for p in paths]
    if _pool is None or _pool_pid != os.getpid():
        _pool = ThreadPoolExecutor(max_workers=SWEEP_READ_THREADS)
        _pool_pid = os.getpid()
    return list(_pool.map(lambda p: _read(p, dtype), paths))
